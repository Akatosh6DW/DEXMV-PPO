"""Parallel, deterministic native evaluation for the S17 registered study."""

from pathlib import Path
import pickle
import sys
import traceback

import mujoco
import numpy as np
from scipy.special import expit

from probe_s17_ball import load_plan, replay, save_json
from s12_physics_pool import PhysicsPool
from s12_physics_worker import read_message, write_message
from s17_ball import BallGrasp, DT, FRICTION, RESIDUAL_BOUND
from s17_formal_control import COMPOUND_FRICTION, INCREMENT_BOUND, MATERIAL, SINGLE, compound_schedule, compose, gain, grade

SWEEP = {}


def load_layers(path):
    if path is None:
        return None
    with Path(path).open("rb") as stream:
        _, actor, _ = pickle.load(stream)
    layers = actor["params"]
    if set(layers) != {"hidden_0", "hidden_1", "hidden_2"}:
        raise ValueError("Unexpected registered actor architecture")
    return tuple(tuple(np.asarray(layers[f"hidden_{i}"][key], np.float32)
                       for key in ("kernel", "bias")) for i in range(3))


def predict(layers, obs):
    for i, (kernel, bias) in enumerate(layers):
        obs = obs@kernel+bias
        if i < 2:
            obs = obs*expit(obs)
    return np.tanh(obs[..., :17])


def native_policy(method, layers, parent=None, *, incremental=False, linear=False):
    latch = 0.
    correction_samples = []

    def target(sim):
        nonlocal latch
        time = (sim.step_count+1)*DT
        if layers is None:
            return sim.reference(time, linear=linear)
        residual = method == "residual"
        obs = sim.observe(residual)
        action = predict(layers, obs)
        if parent is not None:
            latch = float(gain(latch, obs, sim.step_count))
            scale = RESIDUAL_BOUND if residual else (sim.high-sim.low)/2
            action, requested, realized = compose(predict(parent, obs), action, latch, scale)
            correction_samples.append((latch, requested, realized))
        if residual:
            return sim.reference(time)+RESIDUAL_BOUND*action
        if incremental:
            return sim.data.ctrl+INCREMENT_BOUND*action
        return sim.low+(action+1.)*.5*(sim.high-sim.low)

    return target, correction_samples


def condition_args(material, condition):
    settings = MATERIAL[material]
    physics = {key:settings[key] for key in ("timestep", "young", "damping")}
    physics["friction"] = FRICTION
    physics["aligned_single"] = True
    if condition == "compound":
        physics["friction"] = COMPOUND_FRICTION
        physics["pulses"] = compound_schedule(material)
    elif condition not in ("nominal", "single"):
        raise ValueError(condition)
    return physics


def evaluate_one(args):
    plan_path, material, condition, method, layers, parent, seed, traced, incremental, course, linear = args
    key = (plan_path, material, condition)
    if key not in SWEEP:
        SWEEP[key] = BallGrasp(load_plan(plan_path), **condition_args(material, condition))
    sim = SWEEP[key]
    magnitude = MATERIAL[material]["push"] if condition == "single" else 0.
    target, corrections = native_policy(method, layers, parent, incremental=incremental, linear=linear)

    def score(rows):
        if condition == "single":
            pulses = ((*SINGLE, sim.push),)
        else:
            pulses = compound_schedule(material) if condition == "compound" else ()
        return grade(rows, pulses)

    result, trace = replay(sim, seed, jitter=.002, preload=MATERIAL[material]["preload"], push=magnitude,
                           course=course, trace=traced, policy=target, grader=score)
    if corrections:
        latch, requested, realized = map(np.asarray, zip(*corrections))
        active = latch>0.
        result.update(gate_frames=int(active.sum()),
                      requested_max_rad=float(np.max(np.abs(requested))),
                      realized_max_rad=float(np.max(np.abs(realized))),
                      saturated_fraction=float(np.mean(np.abs(requested[active]-realized[active])>1e-6))
                      if active.any() else 0.)
        if trace is not None:
            trace.update(motion_latch=latch, correction_requested=requested, correction_realized=realized)
    return result, trace


def pool(workers):
    return PhysicsPool({}, workers, Path(__file__))


def demonstrate(task):
    plan_path, material, seed = task
    key = (plan_path, material, "nominal")
    if key not in SWEEP:
        SWEEP[key] = BallGrasp(load_plan(plan_path), **condition_args(material, "nominal"))
    sim = SWEEP[key]
    observations, actions = [], []

    def teacher(env):
        target = env.reference((env.step_count+1)*DT)
        observations.append(env.observe())
        actions.append(env.normalize(target))
        return target

    episode, _ = replay(sim, seed, jitter=.002, preload=MATERIAL[material]["preload"],
                        policy=teacher, grader=grade)
    if not episode["delivery"]:
        return episode, None, None
    return episode, np.asarray(observations), np.asarray(actions)


def evaluate(executor, *, plan, material, condition, method, layers, seeds, directory,
             parent=None, incremental=False, course=1., linear=False, traces=True):
    """Persist every episode and a fixed first case plus representative pass/fail."""
    seeds = tuple(seeds)
    directory.mkdir(parents=True, exist_ok=True)
    tasks = [(str(plan), material, condition, method, layers, parent, seed,
              traces, incremental, course, linear) for seed in seeds]
    episodes, saved = [], set()
    for i, (episode, trace) in enumerate(executor.map("evaluate", tasks)):
        episodes.append(episode)
        outcome = "pass" if episode["delivery"] else "fail"
        if traces and (i == 0 or outcome not in saved):
            np.savez_compressed(directory/f"trajectory_{episode['seed']}.npz", **trace)
            saved.add(outcome)
    save_json(directory/"episodes.json", episodes)
    summary = dict(count=len(episodes), mean_sim_steps=float(np.mean([r["simulated_sec"]/DT for r in episodes])))
    for field in ("delivery", "strict_hold", "sustained", "full_quality", "lifted", "numerical_ok"):
        summary[field] = float(np.mean([e[field] for e in episodes]))
    for field in ("peak_strain", "peak_force_n", "peak_penetration_m", "terminal_hold_sec"):
        summary[field+"_max"] = max(e[field] for e in episodes)
        summary[field+"_mean"] = float(np.mean([e[field] for e in episodes]))
    save_json(directory/"summary.json", summary)
    return summary


if __name__ == "__main__":
    mujoco.set_mju_user_warning(lambda message: print(message, file=sys.stderr, flush=True))
    config = read_message(sys.stdin.buffer)
    write_message(sys.stdout.buffer, dict(ready=True, config=config))
    while True:
        try:
            mode, batch = read_message(sys.stdin.buffer)
        except EOFError:
            break
        try:
            function = {"evaluate": evaluate_one, "demonstrate": demonstrate}[mode]
            write_message(sys.stdout.buffer, dict(result=[function(args) for args in batch]))
        except Exception:
            write_message(sys.stdout.buffer, dict(error=traceback.format_exc()))
