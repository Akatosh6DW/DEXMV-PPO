"""Compare geometry, nominal success, and bounded-recovery reference selection."""

import argparse
from collections import defaultdict
from copy import copy
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import sys
import traceback

import mujoco
import numpy as np

from probe_s17_ball import load_plan, replay, save_json
from s12_physics_pool import PhysicsPool
from s12_physics_worker import read_message, write_message
from s17_ball import BallGrasp, DT, END_SEC, FINGERS, MAX_STRAIN, OUT, STAGES_SEC, fraction, smooth
from s17_formal_control import GATE_EARLIEST, GATE_SPEED, MATERIAL, SINGLE, grade
from s17_formal_replay import condition_args, load_layers, predict
from train_s17_soft_repair import PLAN, check_hand

ROOT = OUT.parent / "S18"
STEPS = round(END_SEC / DT)
FORK_TICK = round(GATE_EARLIEST / DT)
BOUNDS = (0., .02, .04, .08)
PRIMARY_BOUND = .04
PRELOADS = (.10, .25, .40, .55)
GEOMETRY = (.25, .25)
DEV = tuple(range(181000, 181012))
TEST = tuple(range(182000, 182032))
PPO = OUT / "F01_registered/soft/residual_s0_adapt/step_000061440/params.pkl"
SIM_FIELDS = ("step_count", "hold", "best", "previous_center", "center_velocity", "last_load", "last_strain")


class Experiment:
    def __init__(self, config):
        self.plan = load_plan(PLAN)
        physics = condition_args("soft", "single")
        if config["friction_scale"] != 1.:
            physics["friction"] *= config["friction_scale"]
        self.sim = BallGrasp(self.plan, **physics)
        sim = self.sim
        contact = sim.model.geom_contype != 0
        sim.model.geom_friction[contact, 0] *= config["friction_scale"]
        self.force = config["force"]
        self.thumb = np.array([sim.model.actuator(i).name.startswith("right_t-") for i in range(sim.model.nu)])
        self.finger_geoms = [sim.model.geom(f"orca_{name}_tip_proxy_fit_02").id for name in FINGERS[:4]]
        self.inward = self.plan.ctrl_press - self.plan.ctrl_touch
        self.inward /= np.max(np.abs(self.inward))
        self.layers = load_layers(PPO) if config["control"] == "ppo" else None

    def endpoint(self, setting):
        preload = np.where(self.thumb, setting[0], setting[1])
        return np.clip(self.plan.ctrl_touch + preload * (self.plan.ctrl_press - self.plan.ctrl_touch),
                       self.sim.low, self.sim.high)

    def reference(self, endpoint):
        sim = self.sim
        amount = smooth(fraction((sim.step_count + 1) * DT, STAGES_SEC[2], STAGES_SEC[3]))
        return sim.initial_ctrl + amount * (endpoint - sim.initial_ctrl)

    def shift_map(self):
        sim = self.sim
        m, d = sim.model, sim.data
        jacobian = np.zeros((3, m.nv))
        pad_jacs = []
        for geom in self.finger_geoms:
            mujoco.mj_jacGeom(m, d, jacobian, None, geom)
            pad_jacs.append(jacobian[:, sim.dofids].copy())
        jac = np.concatenate(pad_jacs)
        jac[:, 0] = 0.  # Leave the wrist actuator at its nominal position.
        return np.linalg.solve(jac.T @ jac + .001 * np.eye(m.nu), jac.T)

    def restore(self, snapshot, fields):
        self.sim.data = copy(snapshot)
        for name, value in fields.items():
            setattr(self.sim, name, copy(value))

    def suffix(self, start, endpoint, setting, seed, bound, pushed):
        sim = self.sim
        rows = list(start)
        applied = sim.push * sim.force_weights
        sim.applied_force = applied if pushed else np.zeros_like(applied)
        before = sim.center.copy()
        paired_force = 0.
        fired = False
        transform = None
        requests = []
        realized = []
        first_correction = None
        while len(rows) < STEPS and rows[-1]["alive"]:
            target = self.reference(endpoint)
            correction = np.zeros_like(target)
            if pushed and bound:
                if not fired and np.linalg.norm(sim.center_velocity[:2]) >= GATE_SPEED:
                    fired = True
                    transform = self.shift_map() if self.layers is None else None
                if fired and self.layers is None:
                    # Follow lateral motion without squeezing when the opposing
                    # pads still carry their pre-push load.
                    drift = sim.center - before + .04 * sim.center_velocity
                    drift[2] = 0.
                    load = min(sim.last_load[0], max(sim.last_load[1:4]))
                    squeeze = .12 * max(0., paired_force - load)
                    correction = transform @ np.tile(drift, 4) + squeeze * self.inward
                elif fired:
                    obs = sim.observe(True)
                    obs[-17:] = sim.normalize(target)
                    correction = bound * predict(self.layers, obs)
                else:
                    before = sim.center.copy()
                    paired_force = min(sim.last_load[0], max(sim.last_load[1:4]))
            correction = np.clip(correction, -bound, bound)
            if first_correction is None and np.any(correction):
                first_correction = sim.step_count * DT
            desired = target + correction
            row = sim.step(desired, precise=True)
            requests.append(float(np.max(np.abs(correction))))
            if row["numerical_ok"]:
                # The solver can clear data.ctrl when it aborts. A cleared
                # simulation state is not an actuator command.
                realized.append(float(np.max(np.abs(sim.data.ctrl - target))))
            rows.append(row)
        score = grade(rows, ((*SINGLE, sim.push),) if pushed else ())
        event = score["events"][0] if pushed else {}
        strain_peak = max(rows, key=lambda row: row["strain"])
        violation = next((row["time"] for row in rows if row["strain"] > MAX_STRAIN), None)
        return dict(thumb=setting[0], opposing=setting[1], seed=seed, pushed=pushed, bound=bound,
                    delivery=score["delivery"], quality=score["full_quality"], recovery=score["sustained"],
                    ready=event.get("ready", False), applied=event.get("applied", False),
                    recovery_sec=event.get("recovery_sec"), hold_sec=rows[-1]["hold_sec"],
                    numerical_ok=rows[-1]["numerical_ok"],
                    elapsed_sec=rows[-1]["time"], peak_strain=strain_peak["strain"],
                    peak_strain_time_sec=strain_peak["time"], first_strain_violation_sec=violation,
                    first_correction_sec=first_correction,
                    peak_force_n=max(row["peak_force_n"] for row in rows),
                    min_volume_ratio=min(row["min_volume"] for row in rows),
                    forbidden_n=max(row["forbidden_force_n"] for row in rows),
                    penetration_m=max(row["depth_m"] for row in rows),
                    request_rad=max(requests, default=0.), realized_rad=max(realized, default=0.),
                    corrections_enabled=fired, physics_substeps=(len(rows)-len(start))*sim.substeps), rows

    def profile(self, setting, seed, bounds):
        sim = self.sim
        sim.reset(seed, jitter=.002, push=self.force, preload=MATERIAL["soft"]["preload"])
        end = self.endpoint(setting)
        before = []
        for _ in range(FORK_TICK):
            row = sim.step(self.reference(end), precise=True)
            before.append(row)
            if not row["alive"]:
                break
        snapshot = copy(sim.data)
        fields = {name: copy(getattr(sim, name)) for name in SIM_FIELDS}
        results = []
        for pushed, bound in [(False, 0.), *((True, bound) for bound in bounds)]:
            self.restore(snapshot, fields)
            result, _ = self.suffix(before, end, setting, seed, bound, pushed)
            result["prefix_substeps"] = len(before) * sim.substeps if not pushed else 0
            results.append(result)
        return results


def worker():
    config = read_message(sys.stdin.buffer)
    exp = Experiment(config)
    write_message(sys.stdout.buffer, dict(ready=True, config=config))
    while True:
        try:
            mode, batch = read_message(sys.stdin.buffer)
        except EOFError:
            return
        try:
            if mode != "profile":
                raise ValueError(mode)
            write_message(sys.stdout.buffer, dict(result=[exp.profile(*item) for item in batch]))
        except Exception:
            write_message(sys.stdout.buffer, dict(error=traceback.format_exc()))


def summarize(rows):
    by_key = defaultdict(list)
    for row in rows:
        by_key[(row["thumb"], row["opposing"], row["pushed"], row["bound"])].append(row)
    return [dict(thumb=a, opposing=b, pushed=pushed, bound=bound, cases=len(data),
                 delivery=sum(row["delivery"] for row in data), recovered=sum(row["recovery"] for row in data),
                 ready=sum(row["ready"] for row in data), applied=sum(row["applied"] for row in data),
                 full_quality=sum(row["quality"] for row in data), gates=sum(row["corrections_enabled"] for row in data),
                 median_strain=float(np.median([row["peak_strain"] for row in data])),
                 max_request_rad=max(row["request_rad"] for row in data),
                 max_realized_rad=max(row["realized_rad"] for row in data))
            for (a, b, pushed, bound), data in sorted(by_key.items())]


def choose(metrics):
    native = {(row["thumb"], row["opposing"]): row for row in metrics if not row["pushed"]}
    recoveries = {bound: {(row["thumb"], row["opposing"]): row["recovered"] for row in metrics
                         if row["pushed"] and row["bound"] == bound} for bound in BOUNDS}
    nominal = max(native, key=lambda key: (native[key]["delivery"], -native[key]["median_strain"], key == GEOMETRY))
    eligible = [key for key in native if native[key]["delivery"] == native[nominal]["delivery"]]
    choice = dict(geometry=GEOMETRY, nominal=nominal)
    for bound in BOUNDS:
        table = recoveries[bound]
        choice[f"recovery_{bound:.2f}"] = max(eligible, key=lambda key: (
            table[key], -native[key]["median_strain"], key == GEOMETRY))
    return choice


def smoke(config):
    exp = Experiment(config)
    sim = exp.sim
    seed = DEV[0]
    preload = MATERIAL["soft"]["preload"]
    expected, _ = replay(sim, seed, jitter=.002, push=config["force"], preload=preload,
                         grader=lambda rows: grade(rows, ((*SINGLE, sim.push),)))
    profile = exp.profile(GEOMETRY, seed, BOUNDS)
    assert (profile[1]["recovery"], profile[1]["peak_strain"], profile[1]["hold_sec"]) == (
        expected["sustained"], expected["peak_strain"], expected["terminal_hold_sec"])
    assert all(row["request_rad"] <= row["bound"] + 1e-12 and row["realized_rad"] <= row["bound"] + 1e-12
               for row in profile)
    assert all(row["ready"] and row["applied"] for row in profile[1:])
    return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "screen", "confirm"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--control", choices=("servo", "ppo"), default="servo")
    parser.add_argument("--force", type=float, default=.8)
    parser.add_argument("--friction-scale", type=float, default=1.)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.mode == "confirm" and args.selection is None:
        parser.error("Confirmation uses a preselected candidate file")
    if not 0. < args.friction_scale <= 1. or not np.isfinite(args.force) or args.force <= 0.:
        parser.error("Use a positive force and a friction scale in (0, 1]")
    selection_bytes = args.selection.read_bytes() if args.selection else None
    config = dict(control=args.control, force=args.force, friction_scale=args.friction_scale)
    protocol = dict(**config, mode=args.mode, limits=BOUNDS,
              selection=str(args.selection), selection_sha256=hashlib.sha256(selection_bytes).hexdigest()
              if selection_bytes else None, primary=PRIMARY_BOUND, dev=DEV, test=TEST,
              fork_tick=FORK_TICK, source=str(PLAN), source_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(),
              ppo_sha256=hashlib.sha256(PPO.read_bytes()).hexdigest() if args.control == "ppo" else None,
              hand=check_hand())
    protocol_path = args.output / "protocol.json"
    if args.resume:
        if args.mode == "smoke" or (args.output / "metrics.csv").exists():
            parser.error("Resume requires an unfinished screen or confirmation")
        if json.loads(protocol_path.read_bytes()) != json.loads(json.dumps(protocol)):
            raise ValueError("Cannot resume with changed cases or inputs")
    else:
        args.output.mkdir(parents=True)
        save_json(protocol_path, protocol)
    if args.mode == "smoke":
        data = smoke(config)
    else:
        if args.mode == "screen":
            candidates, seeds = list(product(PRELOADS, repeat=2)), DEV
        else:
            selection = json.loads(selection_bytes)
            candidates, seeds = sorted({tuple(key) for key in selection.values()}), TEST
        tasks = [(key, seed, BOUNDS) for key, seed in product(candidates, seeds)]
        data = []
        episode_path = args.output / "episodes.jsonl"
        if args.resume:
            with episode_path.open() as stream:
                data = [json.loads(line) for line in stream]
            finished_branches = [(tuple(key), seed, push, bound) for key, seed, limits in tasks
                                 for push, bound in ((False, 0.), *((True, b) for b in limits))]
            actual_branches = [((row["thumb"], row["opposing"]), row["seed"], row["pushed"], row["bound"])
                               for row in data]
            if len(data) % (1 + len(BOUNDS)) or actual_branches != finished_branches[:len(data)]:
                raise ValueError("Incomplete or inconsistent saved profile")
        pool = PhysicsPool(config, args.workers, Path(__file__).resolve())
        try:
            with episode_path.open("a" if args.resume else "x") as sink:
                for offset in range(len(data) // (1 + len(BOUNDS)), len(tasks), 2 * args.workers):
                    for profile in pool.map("profile", tasks[offset:offset + 2 * args.workers]):
                        for row in profile:
                            data.append(row)
                            sink.write(json.dumps(row) + "\n")
                    sink.flush()
                    print(f"{len(data) // (1 + len(BOUNDS))}/{len(tasks)} profiles", flush=True)
        finally:
            pool.close()
    metrics = summarize(data)
    with (args.output / "metrics.csv").open("x") as fd:
        writer = csv.DictWriter(fd, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    if args.mode == "screen":
        selected = choose(metrics)
        save_json(args.output / "selection.json", selected)
        print(selected, flush=True)
    if args.mode == "smoke":
        save_json(args.output / "episodes.json", data)
    print(f"Completed {len(data)} rollouts. Results in {args.output}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        worker()
    else:
        main()
