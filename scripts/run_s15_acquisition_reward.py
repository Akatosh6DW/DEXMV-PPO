"""Controlled shared acquisition shaping, separate from historical S15 pilots.

The upstream acquisition metric exists but S05 replaces the final reward. This
entry explicitly adds that metric back only during the original acquisition
window; it introduces no video angles and changes no success criterion.
"""

import argparse
import json
from pathlib import Path
import sys

import jax.numpy as jp
import run_s15_job as job
from mujoco_playground._src import wrapper
from s13_runtime import digest, write_json


class AcquisitionReward(wrapper.Wrapper):
    def __init__(self, env, weight):
        super().__init__(env)
        if not 0 <= weight <= 3:
            raise ValueError("Acquisition weight outside registered development range")
        self.acquisition_weight = float(weight)

    def reset(self, key):
        state = self.env.reset(key)
        return state.replace(metrics=dict(state.metrics, added_acquisition_reward=jp.float32(0)))

    def step(self, state, action):
        nxt = self.env.step(state, action)
        addition = self.acquisition_weight*nxt.metrics["acquisition_reward"]*self.dt
        return nxt.replace(reward=nxt.reward+addition,
            metrics=dict(nxt.metrics, added_acquisition_reward=addition))


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--acquisition-weight", type=float, default=1.)
    args, rest = p.parse_known_args()
    if rest[rest.index("--stage")+1] != "base":
        p.error("This development entry is registered for fresh base training only")
    if not 0 <= args.acquisition_weight <= 3:
        p.error("Invalid acquisition weight")
    output = Path(rest[rest.index("--output")+1])
    original_factory, original_train = job.make_env, job.runner.train.train

    def factory(*values, **kwargs):
        return AcquisitionReward(original_factory(*values, **kwargs), args.acquisition_weight)

    def train(*values, **kwargs):
        meta = dict(weight=args.acquisition_weight, source_sha256=digest(Path(__file__)),
            formula="old_reward + weight * acquisition_reward * dt",
            acquisition_formula="before 3s: 3*proximity + 2*thumb_contact + 2*broad_pair; otherwise 0",
            video_targets_used=False, physics_changed=False, success_criterion_changed=False,
            reference="explicit S15 reward variant, not historical reward reproduction")
        write_json(output/"acquisition_reward_config.json", meta)
        for name in ("run_config.json", "s15_config.json"):
            path = output/name
            config = json.loads(path.read_text())
            config["acquisition_reward_variant"] = meta
            write_json(path, config)
        return original_train(*values, **kwargs)

    job.make_env, job.runner.train.train = factory, train
    sys.argv = [sys.argv[0], *rest]
    try:
        job.main()
    finally:
        job.make_env, job.runner.train.train = original_factory, original_train


if __name__ == "__main__":
    main()
