"""Lengthen PPO segments while preserving transitions per update/minibatch.

This is a sampling/credit-assignment diagnostic, not a new PPO loss. Longer
segments also change sequence shuffling and random-number partitioning; equal
transition budgets do not imply bitwise-identical stochastic rollouts.
"""

import argparse
import json
from pathlib import Path
import sys

import run_s14_motion_domains as training
from run_s14_job import runner
from s13_runtime import digest, write_json


def configure_segments(kwargs, length):
    expected = dict(num_envs=32, batch_size=32, num_minibatches=4,
        unroll_length=20, num_updates_per_batch=4)
    if any(kwargs.get(k) != v for k,v in expected.items()):
        raise ValueError("Expected the original 32-env S14 update geometry")
    if type(length) is not int or length not in (20, 40, 80):
        raise ValueError("Registered segment lengths are 20, 40 and 80")
    batch_size = 640//length
    result = dict(kwargs, unroll_length=length, batch_size=batch_size)
    if batch_size*result["num_minibatches"] % result["num_envs"]:
        raise ValueError("Invalid Brax batch/environment divisibility")
    return result


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--segment-length", type=int, choices=(20, 40, 80), required=True)
    args, rest = parser.parse_known_args()
    output = Path(rest[rest.index("--output")+1])
    original_train = runner.train.train

    def train(*values, **kwargs):
        updated = configure_segments(kwargs, args.segment_length)
        meta = dict(original_unroll_length=20, unroll_length=updated["unroll_length"],
            original_batch_size=32, batch_size=updated["batch_size"],
            num_envs=32, num_minibatches=4, num_updates_per_batch=4,
            transitions_per_collection_update=2560, transitions_per_minibatch=640,
            control_dt=.05, segment_seconds=args.segment_length*.05,
            ordinary_ppo_loss=True, reward_changed=False, inference_changed=False,
            caveat="Longer segments change bootstrapping, shuffling and RNG partitioning",
            source_sha256=digest(Path(__file__)))
        write_json(output/"segment_config.json", meta)
        path = output/"s14_config.json"
        config = json.loads(path.read_text())
        config["training_segment_override"] = meta
        write_json(path, config)
        return original_train(*values, **updated)

    runner.train.train = train
    sys.argv = [sys.argv[0], *rest]
    try:
        training.main()
    finally:
        runner.train.train = original_train


if __name__ == "__main__":
    main()
