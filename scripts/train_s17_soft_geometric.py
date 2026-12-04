"""PPO over grasp closure parameters derived from the Orca pads and ball geometry."""

import argparse
from contextlib import ExitStack
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import pickle
import sys
from time import time_ns

import mujoco
import numpy as np
from scipy.optimize import least_squares

from probe_s17_ball import load_plan, replay, save_json
from s12_physics_pool import PhysicsPool
from s12_physics_worker import read_message, write_message
from s17_ball import BallGrasp, DT, END_SEC, STAGES_SEC, fraction, smooth
from s17_formal_control import DEV_SEEDS, MATERIAL
from s17_formal_replay import condition_args
from train_s17_soft_repair import PLAN, check_hand, evaluate, evaluate_one

JOINTS = ("right_r-mcp", "right_m-mcp", "right_i-mcp", "right_t-cmc", "right_t-mcp", "right_t-pip")
DIM = 2
COURSE = (.40, .60, .80, 1.)


def pad_chart(plan):
    """Find zero-clearance joint angles and inward directions without using a demonstrator."""
    start = plan.ctrl_open
    env = BallGrasp(replace(plan, ctrl_touch=start, ctrl_press=start))
    model, data = env.model, env.data
    active = np.array([model.actuator(f"{name}_actuator").id for name in JOINTS])
    pads = [np.flatnonzero((env.fingers == finger) & env.pads) for finger in range(4)]
    data.qpos[env.root_qid:env.root_qid + 7] = np.r_[env.goal, env.model_quat]
    fromto = np.zeros(6)

    def fit(clearance):
        def residual(value):
            data.qpos[env.qids] = start
            data.qpos[env.qids[active]] = value
            mujoco.mj_kinematics(model, data)
            distances = [min(mujoco.mj_geomDistance(model, data, int(geom), env.ball_geom, .06, fromto)
                             for geom in group) for group in pads]
            return np.r_[distances - clearance, .003 * (value - start[active])]

        solution = least_squares(residual, start[active], bounds=(env.low[active], env.high[active]))
        target = start.copy()
        target[active] = solution.x
        return target

    touch = fit(np.zeros(4))
    common = fit(np.full(4, -.0012)) - touch
    balance = fit(np.array([-.00065, .00065, .00065, .00065])) - touch
    return touch, np.stack((common, balance)), env.low, env.high


def endpoints(chart, action):
    touch, directions, low, high = chart
    return np.clip(touch + np.clip(action, -2.5, 2.5) @ directions, low, high)


def phase_policy(open_ctrl, chart, action):
    _, _, low, high = chart
    start = 2 * (open_ctrl - low) / (high - low) - 1
    end = 2 * (endpoints(chart, action) - low) / (high - low) - 1
    return dict(phase=np.stack((start, end - start)), feedback=np.zeros((11, 17)))


def training_scene(original, chart):
    touch = chart[0]
    plan = replace(original, ctrl_touch=touch, ctrl_press=touch)
    return BallGrasp(plan, **condition_args("soft", "nominal"))


def rollout(env, chart, item):
    action, seed, level, push = item
    end = endpoints(chart, action)

    def policy(sim):
        close = smooth(fraction((sim.step_count + 1) * DT, STAGES_SEC[2], STAGES_SEC[3]))
        return sim.initial_ctrl + close * (end - sim.initial_ctrl)

    result, _ = replay(env, seed, jitter=.002, course=level, push=push, precise=False, policy=policy)
    return (result["return_sum"] / (END_SEC / DT) + 2 * min(3, result["longest_hold_sec"])
            + 2 * min(3, result["terminal_hold_sec"]) - 6 * max(0., result["peak_strain"] - .3)
            - 4 * max(0., result["peak_penetration_m"] / .003 - 1) - 2 * float(not result["numerical_ok"]))


def training_worker():
    config = read_message(sys.stdin.buffer)
    original = load_plan(PLAN)
    chart = pad_chart(original)
    env = training_scene(original, chart)
    write_message(sys.stdout.buffer, dict(ready=True, config=config))
    while True:
        try:
            mode, batch = read_message(sys.stdin.buffer)
        except EOFError:
            return
        if mode != "rollout":
            raise ValueError(mode)
        write_message(sys.stdout.buffer, dict(result=[rollout(env, chart, item) for item in batch]))


class InlineEvaluator:
    def __init__(self, plan):
        self.plan = plan
        self.sims = {}

    def map(self, mode, batch):
        if mode != "evaluate":
            raise ValueError(mode)
        results = []
        for condition, seed, params, traced in batch:
            if condition not in self.sims:
                self.sims[condition] = BallGrasp(self.plan, **condition_args("soft", condition))
            results.append(evaluate_one(self.sims[condition], condition, seed, params, traced))
        return results


def run_binding(args, plan, chart):
    recipe = {key: value for key, value in vars(args).items() if key not in ("resume", "output", "parent")}
    reference = phase_policy(plan.ctrl_open, chart, np.zeros(DIM, np.float32))["phase"]
    return dict(recipe=recipe, scene_plan_sha256=sha256(PLAN.read_bytes()).hexdigest(),
                reference_sha256=sha256(reference.tobytes()).hexdigest(),
                parent_sha256=sha256(args.parent.read_bytes()).hexdigest() if args.parent else None)


def train(args):
    import jax
    import jax.numpy as jp
    import optax

    plan = load_plan(PLAN)
    chart = pad_chart(plan)
    rng = np.random.default_rng(args.seed)
    loc = jp.zeros(DIM)
    if args.parent:
        with args.parent.open("rb") as stream:
            _, parent = pickle.load(stream)
        loc = jp.asarray(parent["action_mean"])
    log_std = jp.log(jp.full(DIM, args.std))
    params = (loc, log_std)
    optimizer = optax.adam(.055)
    state = optimizer.init(params)
    last_batch, last_reward = 0, None
    progress = args.output / "optimizer_state.pkl"
    contract = run_binding(args, plan, chart)
    if args.resume:
        if json.loads((args.output / "training_protocol.json").read_text()) != contract:
            raise ValueError("Geometry PPO resume differs from the recorded experiment")
        if progress.is_file():
            last_batch, last_reward, params, state, rng_state = pickle.loads(progress.read_bytes())
            if not 0 <= last_batch <= args.batches:
                raise ValueError("Invalid geometry PPO resume budget")
            params, state = jax.tree.map(jp.asarray, (params, state))
            rng.bit_generator.state = rng_state
    else:
        save_json(args.output / "training_protocol.json", contract)

    def commit(batch, reward):
        pending = progress.with_suffix(".tmp")
        pending.write_bytes(pickle.dumps((batch, reward, *jax.device_get((params, state)), rng.bit_generator.state)))
        pending.replace(progress)

    def log_prob(weights, sample):
        mean, log_scale = weights
        return -jp.sum(.5 * ((sample - mean) * jp.exp(-log_scale)) ** 2 + log_scale, axis=-1)

    @jax.jit
    def update(weights, state, actions, lp, advantage):
        def loss(candidate):
            ratio = jp.exp(log_prob(candidate, actions) - lp)
            return -jp.mean(jp.minimum(ratio * advantage, jp.clip(ratio, .8, 1.2) * advantage))

        gradients = jax.grad(loss)(weights)
        changes, state = optimizer.update(gradients, state, weights)
        new_mean, new_std = optax.apply_updates(weights, changes)
        return (new_mean, jp.clip(new_std, np.log(.15), np.log(1.4))), state

    if args.inline_physics:
        zeros = jp.zeros(args.samples, dtype=jp.float32)
        warm = update(params, state, jp.zeros((args.samples, DIM), dtype=jp.float32), zeros, zeros)
        jax.block_until_ready(warm)
        del warm
        print("Compiled the geometry PPO update without advancing the optimizer", flush=True)

    save_json(args.output / "chart.json", dict(joint_names=JOINTS, touch=chart[0], directions=chart[1],
                                               reset_schedule=COURSE if args.course else [1.],
                                               seed=args.seed, push=args.push, samples=args.samples))
    rows = []

    def checkpoint(i, course, reward=None):
        action_mean = np.asarray(params[0])
        path = args.output / f"batch_{i:03d}"
        if path.is_dir():
            recorded = json.loads((path / "evaluation.json").read_text())
            if recorded["action_mean"] != action_mean.tolist():
                raise ValueError(f"Geometry PPO checkpoint disagrees with its optimizer state at {path}")
        else:
            partial = path.with_suffix(".partial")
            if partial.exists():
                partial.rename(path.with_suffix(f".partial.{time_ns()}"))
            partial.mkdir()
            actor = phase_policy(plan.ctrl_open, chart, action_mean)
            actor["action_mean"] = action_mean
            (partial / "params.pkl").write_bytes(pickle.dumps((None, actor)))
            result = evaluate(evaluator, partial, actor, DEV_SEEDS, ("nominal", "single"))
            recorded = dict(batch=i, total_rollouts=i * args.samples, course=course,
                            training_mean_return=reward, action_mean=action_mean.tolist(), **result)
            save_json(partial / "evaluation.json", recorded)
            partial.rename(path)
        rows.append(recorded)
        temporary = args.output / "metrics.tmp"
        with temporary.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(args.output / "metrics.csv")
        print(rows[-1], flush=True)

    from train_s17_soft_repair import __file__ as evaluator_path

    def course_at(batch):
        return COURSE[min(3, (batch - 1) * 4 // args.batches)] if args.course and batch else 1.

    with ExitStack() as resources:
        if args.inline_physics:
            scene = training_scene(plan, chart)
            evaluator = InlineEvaluator(plan)

            def sample_returns(batch):
                return [rollout(scene, chart, item) for item in batch]
        else:
            with_pool = PhysicsPool({}, args.workers, Path(__file__).resolve())
            resources.callback(with_pool.close)
            evaluator = PhysicsPool({}, args.workers, Path(evaluator_path).resolve())
            resources.callback(evaluator.close)

            def sample_returns(batch):
                return with_pool.map("rollout", batch)

        for path in sorted(args.output.glob('batch_[0-9][0-9][0-9]')):
            idx = int(path.name.removeprefix('batch_'))
            if idx < last_batch:
                rows.append(json.loads((path / 'evaluation.json').read_text()))
            elif idx > last_batch:
                raise ValueError(f"Geometry checkpoint is ahead of optimizer state at {path}")
        if [row["batch"] for row in rows] != list(range(0, last_batch, args.interval)):
            raise ValueError("Geometry PPO resume is missing a completed evaluation checkpoint")
        if last_batch % args.interval == 0 or last_batch == args.batches:
            checkpoint(last_batch, course_at(last_batch), last_reward)
        for i in range(last_batch + 1, args.batches + 1):
            loc, log_std = map(np.asarray, params)
            samples = loc + rng.normal(size=(args.samples, DIM)) * np.exp(log_std)
            course = course_at(i)
            seeds = rng.integers(1_000_000, 2**31, size=args.samples)
            push = MATERIAL["soft"]["push"] if args.push else 0.
            batch = [(a, int(seed), course, push) for a, seed in zip(samples, seeds, strict=True)]
            returns = np.asarray(sample_returns(batch))
            samples = jp.asarray(samples, dtype=jp.float32)
            log_probs = log_prob(params, samples)
            advantages = jp.asarray((returns - returns.mean()) / max(1e-6, returns.std()))
            for _ in range(4):
                params, state = update(params, state, samples, log_probs, advantages)
            reward = float(returns.mean())
            commit(i, reward)
            print(f"Committed geometry PPO batch {i}/{args.batches}, mean return {reward:.6f}", flush=True)
            if i % args.interval == 0 or i == args.batches:
                checkpoint(i, course, reward)
    best = max(rows, key=lambda row: (row["nominal_delivery"], row["single_sustained"]))
    save_json(args.output / "summary.json", dict(first=rows[0], last=rows[-1], best=best))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=501)
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--interval", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--std", type=float, default=.85)
    parser.add_argument("--course", action="store_true")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--inline-physics", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.batches, args.samples, args.interval, args.std) <= 0:
        parser.error("Training counts and exploration scale must be positive")
    if args.inline_physics and args.workers != 1:
        parser.error("Inline geometry physics uses one worker")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    save_json(args.output / "hand_model.json", check_hand())
    train(args)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        training_worker()
    else:
        main()
