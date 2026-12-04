"""Train and verify phase-conditioned absolute control on the frozen S17 soft ball."""

import argparse
import csv
from dataclasses import asdict, replace
from functools import partial
import hashlib
import json
from pathlib import Path
import pickle
import sys
import xml.etree.ElementTree as ET

import numpy as np

from probe_s17_ball import load_plan, replay, save_json
from s12_physics_pool import PhysicsPool
from s12_physics_worker import read_message, write_message
from s17_ball import BallGrasp, DT, END_SEC, OUT, PHASE_OBS_COLUMN, STAGES_SEC, scene_xml
from s17_formal_control import DEV_SEEDS, MATERIAL, SINGLE, compound_schedule, grade
from s17_formal_replay import condition_args

PLAN = OUT / "inputs/grasp_plan.json"
DATA = OUT / "F01_registered/soft/teacher/trajectories.npz"
OUTPUT = OUT / "development/soft_repair"
TEST_SEEDS = tuple(range(176000, 176064))
FEEDBACK = slice(51, 62)
LIMIT = 1 - 1e-7


def hand_signature(root):
    def named(tag, prefix):
        return {node.get("name"): dict(node.attrib) for node in root.iter(tag)
                if node.get("name", "").startswith(prefix)}

    mount = root.find(".//body[@name='right_mount']")
    return dict(joints=named("joint", "right_"), geoms=named("geom", "orca_"),
                actuators=[dict(node.attrib) for node in root.find("actuator")],
                links={body.get("name"): (dict(body.attrib), [dict(inertial.attrib)
                        for inertial in body.findall("inertial")]) for body in mount.findall(".//body")})


def check_hand():
    plan = load_plan(PLAN)
    physics = condition_args("soft", "nominal")
    actual = ET.fromstring(scene_xml(plan.diameter, physics["timestep"], plan, physics["young"],
                                    physics["friction"], physics["damping"]))
    hand = hand_signature(actual)
    reference = {}
    for work in ("S07", "S09", "S10"):
        source = OUT.parent / work / "inputs/model.xml"
        if hand != hand_signature(ET.parse(source).getroot()):
            raise ValueError(f"Orca hand definition differs from {source}")
        reference[work] = hashlib.sha256(source.read_bytes()).hexdigest()
    return dict(matched_source_sha256=reference, hand_joints=len(hand["joints"]),
                hand_actuators=len(hand["actuators"]), hand_geoms=len(hand["geoms"]),
                pinky_actuators=[item["name"] for item in hand["actuators"]
                                 if item["joint"].startswith("right_p-")])


def phase_basis(phase, xp=np):
    time = phase * END_SEC + DT
    close = xp.clip((time - STAGES_SEC[2]) / (STAGES_SEC[3] - STAGES_SEC[2]), 0, 1)
    return xp.stack((xp.ones_like(close), close * close * (3 - 2 * close)), axis=-1)


def clone(path):
    with np.load(path) as data:
        phase = data["obs"][..., PHASE_OBS_COLUMN]
        target = data["action"]
    basis = phase_basis(phase).reshape(-1, 2)
    weights, _, rank, _ = np.linalg.lstsq(basis, target.reshape(-1, 17), rcond=None)
    if rank != 2:
        raise ValueError("Demonstrations must include open and closed phases")
    error = float(np.max(np.abs(basis @ weights - target.reshape(-1, 17))))
    return weights.astype(np.float32), error


def mean(params, obs, xp=np):
    spline = phase_basis(obs[..., PHASE_OBS_COLUMN], xp) @ params["phase"]
    feedback = xp.clip(obs[..., FEEDBACK], -1, 1) @ params["feedback"]
    return xp.arctanh(xp.clip(spline + feedback, -LIMIT, LIMIT))


def evaluate_one(sim, condition, seed, params, traced):
    push = MATERIAL["soft"]["push"] if condition == "single" else 0.

    def target(env):
        u = np.tanh(mean(params, env.observe()))
        return env.low + (u + 1.) * (env.high - env.low) / 2

    def score(rows):
        pulses = ((*SINGLE, sim.push),) if condition == "single" else ()
        if condition in ("compound", "compound_effective"):
            pulses = compound_schedule("soft")
        return grade(rows, pulses)

    return replay(sim, seed, jitter=.002, preload=MATERIAL["soft"]["preload"],
                  push=push, policy=target, grader=score, trace=traced)


def worker():
    config = read_message(sys.stdin.buffer)
    plan = load_plan(PLAN)
    sims = {}
    write_message(sys.stdout.buffer, dict(ready=True, config=config))
    while True:
        try:
            mode, batch = read_message(sys.stdin.buffer)
        except EOFError:
            return
        if mode != "evaluate":
            raise ValueError(mode)
        results = []
        for condition, seed, params, traced in batch:
            if condition not in sims:
                if condition == "compound_effective":
                    from evaluate_s17_effective_friction import effective_model
                    sims[condition] = effective_model(plan, "soft")
                else:
                    sims[condition] = BallGrasp(plan, **condition_args("soft", condition))
            results.append(evaluate_one(sims[condition], condition, seed, params, traced))
        write_message(sys.stdout.buffer, dict(result=results))


def evaluate(executor, output, params, seeds, conditions):
    result = {}
    for condition in conditions:
        directory = output / condition
        directory.mkdir(parents=True)
        batch = [(condition, seed, params, i == 0) for i, seed in enumerate(seeds)]
        episodes = []
        for episode, trajectory in executor.map("evaluate", batch):
            episodes.append(episode)
            if trajectory is not None:
                np.savez_compressed(directory / f"trajectory_{episode['seed']}.npz", **trajectory)
        save_json(directory / "episodes.json", episodes)
        for key in ("delivery", "lifted", "strict_hold", "full_quality", "sustained"):
            result[f"{condition}_{key}"] = sum(episode[key] for episode in episodes)
    return result


def train_job(args, executor):
    from brax.training.networks import FeedForwardNetwork
    from jax import tree
    from train_s17_ball import EPISODE_STEPS, OrcaBallEnv, initialize, jax, jp, network_factory, train, wrapper

    settings = MATERIAL["soft"]
    config = dict(plan=asdict(load_plan(PLAN)), physics=condition_args("soft", "nominal"),
                  residual=False, jitter=.002, push=settings["push"] if args.push else 0.,
                  preload=settings["preload"], course=1.)
    config = json.loads(json.dumps(config, default=lambda x: x.tolist()))
    env = OrcaBallEnv(config, args.workers)
    phase, action_error = clone(DATA)
    fitted = dict(phase=phase, feedback=np.zeros((11, 17), np.float32),
                  scale=np.full(17, np.log(np.expm1(args.std - .001)), np.float32))
    save_json(args.output / "cloning.json", dict(max_normalized_action_error=action_error,
                                                 dataset=str(DATA), initial_std=args.std))

    def factory(observation_size, action_size, **kwargs):
        net = network_factory(observation_size, action_size, **kwargs)

        def apply(_normalizer, params, obs):
            loc = mean(params, obs["state"], jp)
            return jp.concatenate((loc, jp.broadcast_to(params["scale"], loc.shape)), axis=-1)

        return replace(net, policy_network=FeedForwardNetwork(
            init=lambda _: tree.map(jp.asarray, fitted), apply=apply))

    _, (stats, _, critic) = initialize(env, args.seed)
    if args.parent:
        fitted = pickle.loads(args.parent.read_bytes())[1]
    params = (stats, tree.map(jp.asarray, fitted), critic)
    rows = []

    def checkpoint(step, _inference, weights):
        weights = jax.device_get(weights)
        path = args.output / f"step_{step:09d}"
        path.mkdir()
        (path / "params.pkl").write_bytes(pickle.dumps(weights))
        result = evaluate(executor, path, weights[1], DEV_SEEDS, ("nominal", "single"))
        rows.append(dict(step=int(step), **result))
        with (args.output / "metrics.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(rows[-1], flush=True)

    try:
        train.train(environment=env, num_timesteps=args.steps, num_envs=16, num_eval_envs=1,
                    episode_length=EPISODE_STEPS, batch_size=16, num_minibatches=4, unroll_length=20,
                    num_updates_per_batch=2, num_resets_per_eval=0, learning_rate=args.lr, entropy_cost=0.,
                    discounting=.99, normalize_observations=False, reward_scaling=1., network_factory=factory,
                    wrap_env_fn=partial(wrapper.wrap_for_brax_training, full_reset=True), seed=args.seed,
                    num_evals=1 + args.steps // args.interval, run_evals=False, restore_params=params,
                    restore_value_fn=True, policy_params_fn=checkpoint)
    finally:
        env.native.pool.close()
    expected = list(range(0, args.steps + 1, args.interval))
    if [row["step"] for row in rows] != expected:
        raise ValueError(f"Incomplete checkpoint series {rows}")
    summary = {}
    for name in ("nominal_delivery", "single_sustained"):
        best = max(rows, key=lambda row: row[name])
        summary[name] = dict(first=rows[0][name], last=rows[-1][name], max=best[name],
                             best_step=best["step"], starts=len(DEV_SEEDS))
    save_json(args.output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate", "clone"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--seed", type=int, default=401)
    parser.add_argument("--steps", type=int, default=5120)
    parser.add_argument("--interval", type=int, default=2560)
    parser.add_argument("--std", type=float, default=.008)
    parser.add_argument("--lr", type=float, default=3e-6)
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--conditions", nargs="+", choices=("nominal", "single", "compound", "compound_effective"),
                        default=("nominal", "single", "compound_effective"))
    args = parser.parse_args()
    if args.mode == "evaluate" and args.parent is None:
        parser.error("Evaluation requires a frozen --parent checkpoint")
    if args.mode == "train" and (args.interval <= 0 or args.steps <= 0 or args.steps % args.interval
                                  or args.interval % 1280 or args.std <= .001):
        parser.error("Choose positive step and interval multiples of 1280 and std > .001")
    args.output.mkdir(parents=True)
    save_json(args.output / "hand_model.json", check_hand())
    parent_sha256 = hashlib.sha256(args.parent.read_bytes()).hexdigest() if args.parent else None
    save_json(args.output / "run.json", vars(args) | dict(output=str(args.output), parent=str(args.parent),
                                                         parent_sha256=parent_sha256, test_seeds=list(TEST_SEEDS)))
    executor = PhysicsPool({}, args.workers, Path(__file__).resolve())
    try:
        if args.mode == "train":
            train_job(args, executor)
            return
        if args.mode == "clone":
            phase, error = clone(DATA)
            params = dict(phase=phase, feedback=np.zeros((11, 17), np.float32))
            seeds = DEV_SEEDS
            conditions = ("nominal", "single")
            save_json(args.output / "cloning.json", dict(max_normalized_action_error=error))
        else:
            params = pickle.loads(args.parent.read_bytes())[1]
            seeds = TEST_SEEDS
            conditions = args.conditions
        result = evaluate(executor, args.output, params, seeds, conditions)
        save_json(args.output / "summary.json", dict(starts=len(seeds), **result))
        print(result, flush=True)
    finally:
        executor.close()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        worker()
    else:
        main()
