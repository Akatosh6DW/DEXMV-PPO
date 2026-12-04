"""Add dense 3-D position retention without changing physics or success labels.

Unlike the pad-height bonus, this signal remains informative when a valid pad
pair is briefly lost. It is disabled on forbidden contact and penetration.
"""

import argparse
import json
from pathlib import Path
import sys

import jax.numpy as jp

import run_s14_critic as training
import run_s14_job as job
from mujoco_playground._src import wrapper
from s13_runtime import digest, write_json


class PositionRetention(wrapper.Wrapper):
    def __init__(self, env, weight=5., length=.01):
        super().__init__(env)
        if not 0 <= weight <= 20 or not .001 <= length <= .05:
            raise ValueError("Invalid bounded position reward configuration")
        self.position_weight = float(weight)
        self.position_length = float(length)

    def reset(self, key):
        state = self.env.reset(key)
        return state.replace(metrics=dict(state.metrics, position_retention=jp.float32(0)))

    def step(self, state, action):
        nxt = self.env.step(state, action)
        error = jp.linalg.norm(self.env._cube_pos(nxt.data) - nxt.info["cube_spawn_pos"])
        clean = (nxt.metrics["substep_forbidden"] == 0) & (nxt.metrics["substep_penetration"] <= .003)
        active = clean & (nxt.metrics["released"] > 0) & (nxt.done == 0)
        retention = jp.where(active, jp.exp(-error / self.position_length), 0.)
        return nxt.replace(reward=nxt.reward + self.position_weight * self.dt * retention,
            metrics=dict(nxt.metrics, position_retention=retention))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--position-weight", type=float, default=5.)
    parser.add_argument("--position-length", type=float, default=.01)
    args, rest = parser.parse_known_args()
    output = Path(rest[rest.index("--output") + 1])
    if output.exists():
        parser.error("Use a fresh output directory")
    original_factory, original_train = job.make_env, job.runner.train.train

    def factory(*values, **kwargs):
        return PositionRetention(original_factory(*values, **kwargs),
                                 args.position_weight, args.position_length)

    def train(*values, **kwargs):
        metadata = dict(weight=args.position_weight, length_m=args.position_length,
            target="initial object center", term="weight*dt*exp(-position_error/length)",
            gate="released and alive and clean; no pad-pair requirement",
            success_criteria_changed=False, observations_changed=False,
            deployment_wrapper_required=False, source_sha256=digest(Path(__file__)))
        write_json(output / "position_reward_config.json", metadata)
        config = json.loads((output / "s14_config.json").read_text())
        config.update(reward="historical plus dense 3D position retention", position_reward=metadata)
        write_json(output / "s14_config.json", config)
        return original_train(*values, **kwargs)

    job.make_env, job.runner.train.train = factory, train
    sys.argv = [sys.argv[0], *rest]
    try:
        training.main()
    finally:
        job.make_env, job.runner.train.train = original_factory, original_train


if __name__ == "__main__":
    main()
