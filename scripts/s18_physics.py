"""Native S18 candidate, action, and rollout definitions shared by training and evaluation."""

from copy import copy
from dataclasses import dataclass
from pathlib import Path
import sys
import traceback

import mujoco
import numpy as np

from probe_s17_ball import load_plan
from probe_s18_retarget import SIM_FIELDS
from s12_physics_worker import read_message, write_message
from s17_ball import BallGrasp, CENTER, DT, END_SEC, FINGERS, FRICTION, MAX_STRAIN, OUT, STAGES_SEC, fraction, smooth
from s17_formal_control import MATERIAL, grade
from train_s17_soft_repair import PLAN


STUDY = OUT.parent / "S18/F01_learned"
CAPS = (.01, .04, .08)
ACTION_RAD = .08
CANDIDATES = ((0., 0.), (-.15, -.15), (-.15, .15), (.15, -.15), (.15, .15), (0., .30))
START = 114
END = round(END_SEC / DT)
ACTION_DIM = 4
OBS_DIM = 18
TRAIN = ("soft_lower", "soft_regular", "soft_slick", "rigid_regular")
VALID = ("soft_validation", "rigid_validation")
TEST = ("soft_nominal", "soft_stiffer", "soft_low_friction", "rigid_heldout", "soft_three_pulses")


@dataclass(frozen=True)
class Context:
    young: float | None
    friction: float
    force: float
    ticks: tuple[int, ...]
    count: int = 1


CONTEXTS = {
    "soft_lower": Context(9_000., .96, .72, (120, 123, 127)),
    "soft_regular": Context(10_000., 1., .80, (120, 123, 127)),
    "soft_slick": Context(10_000., .84, .76, (120, 123, 127)),
    "rigid_regular": Context(None, .94, 3.60, (120, 123, 127)),
    "soft_validation": Context(10_000., .91, .78, (121, 125)),
    "rigid_validation": Context(None, .89, 3.65, (121, 125)),
    "soft_nominal": Context(10_000., 1., .80, (123,)),
    "soft_stiffer": Context(12_000., .94, .82, (129, 136)),
    "soft_low_friction": Context(10_000., .75, .80, (129, 136)),
    "rigid_heldout": Context(None, .78, 3.75, (129, 136)),
    "soft_three_pulses": Context(10_000., .60, .50, (117, 138, 159), 3),
}


def actor_obs(displacement, velocity, loads, strain, soft, cap, phase, previous):
    """Sensor units independent of embodiment joint indices and world origin."""
    return np.concatenate((np.clip(displacement / .012, -3, 3), np.clip(velocity / .2, -3, 3),
                           np.clip(np.log1p(np.maximum(0, loads[:4])), 0., 2.),
                           [strain / MAX_STRAIN, float(soft), cap / ACTION_RAD, phase], previous)).astype(np.float32)


def actuator_axes(model, data, dofs, pad_ids, inward, thumb):
    local = np.zeros((3, model.nv))
    jacs = []
    for geom in pad_ids:
        mujoco.mj_jacGeom(model, data, local, None, geom)
        jacs.append(local[:, dofs].copy())
    jac = np.concatenate(jacs)
    jac[:, 0] = 0.
    lateral = np.linalg.solve(jac.T @ jac + .001 * np.eye(len(dofs)), jac.T)
    x = lateral @ np.tile((1., 0., 0.), len(pad_ids))
    y = lateral @ np.tile((0., 1., 0.), len(pad_ids))
    axes = np.stack((inward, inward * np.where(thumb, 1., -1.), x, y), axis=1)
    return axes / np.maximum(np.linalg.norm(axes, ord=np.inf, axis=0), 1e-8)


def correction(axes, action, cap):
    # The budget is a physical clamp on the same action, not a gain multiplier.
    raw = ACTION_RAD * (axes @ np.asarray(action))
    return np.clip(raw, -cap, cap), raw


def schedule(context, seed):
    rng = np.random.default_rng(seed + 911)
    theta = rng.uniform(0., 2. * np.pi)
    ticks = context.ticks if context.count > 1 else (int(rng.choice(context.ticks)),)
    return tuple((int(tick), 2, tuple(context.force * x for x in (np.cos(theta + j * 2.0944),
                  np.sin(theta + j * 2.0944), 0.))) for j, tick in enumerate(ticks))


def network_action(weights, obs):
    if weights is None:
        return np.zeros(ACTION_DIM, np.float32)
    for w, b in weights:
        obs = np.tanh(w @ obs + b)
    return obs


class World:
    def __init__(self, name):
        self.context = info = CONTEXTS[name]
        self.soft = info.young is not None
        self.plan = load_plan(PLAN)
        kind = MATERIAL["soft" if self.soft else "rigid"]
        self.sim = sim = BallGrasp(self.plan, timestep=kind["timestep"], young=info.young,
                                   damping=kind["damping"], friction=FRICTION * info.friction)
        sim.model.geom_friction[sim.model.geom_contype != 0, 0] *= info.friction
        self.preload = kind["preload"]
        self.thumb = np.array([sim.model.actuator(i).name.startswith("right_t-") for i in range(sim.model.nu)])
        self.pad_ids = [sim.model.geom(f"orca_{finger}_tip_proxy_fit_02").id for finger in FINGERS[:4]]
        self.inward = self.plan.ctrl_press - self.plan.ctrl_touch

    def prefix(self, candidate, seed, precise):
        sim = self.sim
        sim.external_schedule.fill(0.)
        sim.scheduled_push = True
        sim.reset(seed, jitter=.002, preload=self.preload)
        group = self.preload + np.where(self.thumb, candidate[0], candidate[1])
        self.endpoint = np.clip(self.plan.ctrl_touch + group * self.inward, sim.low, sim.high)
        self.rows = []
        for _ in range(START):
            amount = smooth(fraction((sim.step_count + 1) * DT, STAGES_SEC[2], STAGES_SEC[3]))
            row = sim.step(sim.initial_ctrl + amount * (self.endpoint - sim.initial_ctrl), precise=precise)
            self.rows.append(row)
            if not row["alive"]:
                break
        self.anchor = sim.center.copy()
        self.axes = actuator_axes(sim.model, sim.data, sim.dofids, self.pad_ids, self.inward, self.thumb)
        self.seed = seed

    def suffix(self, cap, pushed):
        sim = self.sim
        self.planned = schedule(self.context, self.seed) if pushed else ()
        sim.external_schedule.fill(0.)
        for tick, count, vector in self.planned:
            sim.external_schedule[tick:tick + count] = vector
        self.cap = cap
        self.active = False
        self.prev = np.zeros(ACTION_DIM, np.float32)
        self.clipped_count = 0
        self.max_applied = 0.
        self.sum_sq_delta = 0.

    def obs(self):
        sim = self.sim
        speed = np.linalg.norm(sim.center_velocity[:2])
        if not self.active:
            self.active = speed >= .028
            if not self.active and np.linalg.norm(sim.center - self.anchor) < .003:
                self.anchor = .9 * self.anchor + .1 * sim.center
        return actor_obs(sim.center - self.anchor, sim.center_velocity, sim.last_load, sim.last_strain,
                         self.soft, self.cap, (sim.step_count - START) / (END - START), self.prev)

    def step(self, action, precise=False):
        sim = self.sim
        requested, raw = correction(self.axes, action, self.cap)
        if not self.active:
            requested *= 0.
            raw *= 0.
        self.prev = np.asarray(action, np.float32) if self.active else np.zeros(ACTION_DIM, np.float32)
        row = sim.step(self.endpoint + requested, precise=precise)
        self.rows.append(row)
        if row["numerical_ok"]:
            delta = sim.data.ctrl - self.endpoint
            self.max_applied = max(self.max_applied, float(np.max(np.abs(delta))))
            self.sum_sq_delta += float(np.mean(delta ** 2))
        self.clipped_count += int(np.any(np.abs(raw) > self.cap + 1e-9))
        done = len(self.rows) == END or not row["alive"]
        reward = (.65 * row["valid"] + .20 * row["lifted"]
                  - 4.0 * max(0., row["strain"] - .23)
                  - .45 * min(1., row["forbidden_force_n"] / .02)
                  - 30. * max(0., row["depth_m"] - .002)
                  - .003 * np.sum((requested / ACTION_RAD) ** 2) - 2. * (not row["alive"]))
        return float(reward), done

    def result(self):
        rows, pulses = self.rows, self.planned
        scored = grade(rows, pulses)
        if pulses:
            first, last = pulses[0][0], pulses[-1][0] + pulses[-1][1]
        else:
            first = last = START
        peaks = [max((row["strain"] for row in subset), default=0.) for subset in
                 (rows[:first], rows[first:last], rows[last:])]
        return dict(**scored, phase_strain=peaks, through_tick=len(rows),
                    numerical_ok=rows[-1]["numerical_ok"], max_residual_rad=self.max_applied,
                    residual_rms_rad=float(np.sqrt(self.sum_sq_delta / max(1, len(rows)-START))),
                    clipped_ticks=self.clipped_count, forbidden_n=max(row["forbidden_force_n"] for row in rows),
                    peak_force_n=max(row["peak_force_n"] for row in rows), depth_m=max(row["depth_m"] for row in rows),
                    requested_cap=self.cap, latest_hold_sec=rows[-1]["hold_sec"])

    def evaluate(self, candidate_id, seed, caps, weights):
        self.prefix(CANDIDATES[candidate_id], seed, precise=True)
        sim = self.sim
        snapshot = copy(sim.data)
        prefix_rows = list(self.rows)
        fields = {field: copy(getattr(sim, field)) for field in SIM_FIELDS}
        origin = self.anchor.copy()
        results = []
        for pushed, cap in [(False, 0.), *((True, cap) for cap in caps)]:
            sim.data = copy(snapshot)
            self.anchor = origin.copy()
            self.rows = list(prefix_rows)
            for field, value in fields.items():
                setattr(sim, field, copy(value))
            self.suffix(cap, pushed)
            while len(self.rows) < END and self.rows[-1]["alive"]:
                obs = self.obs()
                self.step(network_action(weights, obs) if cap else np.zeros(ACTION_DIM), precise=True)
            results.append(dict(candidate=candidate_id, seed=seed, pushed=pushed, cap=cap, **self.result()))
        return results


def worker():
    config = read_message(sys.stdin.buffer)
    workers_worlds = {}
    training = {}
    write_message(sys.stdout.buffer, dict(ready=True, config=config))

    def world(name):
        if name not in workers_worlds:
            workers_worlds[name] = World(name)
        return workers_worlds[name]

    def reset(item):
        if item is None:
            return None
        slot, name, candidate, seed, cap = item
        # Keep a private mutable world for every active training slot.
        worlds = training.setdefault(slot, {})
        if name not in worlds:
            worlds[name] = World(name)
        env = worlds[name]
        env.prefix(CANDIDATES[candidate], seed, precise=False)
        env.suffix(cap, True)
        return env.obs()

    def step(item):
        slot, name, action = item
        env = training[slot][name]
        if not env.rows[-1]["alive"]:
            return env.obs(), -2., True, env.result()
        tick = env.sim.step_count
        precise = any(start <= tick < start + 4 for start, _, _ in env.planned)
        reward, done = env.step(action, precise=precise)
        return env.obs(), reward, done, env.result() if done else None

    while True:
        try:
            mode, batch = read_message(sys.stdin.buffer)
        except EOFError:
            return
        try:
            if mode == "eval":
                results = [[dict(context=name, **row) for row in world(name).evaluate(*args)] for name, *args in batch]
            else:
                results = [{"reset": reset, "step": step}[mode](item) for item in batch]
            write_message(sys.stdout.buffer, dict(result=results))
        except Exception:
            write_message(sys.stdout.buffer, dict(error=traceback.format_exc()))


if __name__ == "__main__":
    worker()
