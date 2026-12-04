"""Concentrate online PPO sampling around the unchanged 10-second push event.

Only the training time limit changes. Evaluations remain 800 steps, and the
existing Brax truncation masks are retained rather than imposing a drop penalty.
"""

import argparse
import json
import math
from pathlib import Path
import sys

import run_s14_condition_mixture as mixture
from s13_runtime import digest, write_json


def training_horizon(seconds, dt):
    if not math.isfinite(seconds) or not 11 <= seconds <= 40:
        raise ValueError("Training time limit must be 11--40 seconds")
    steps = int(round(seconds/dt))
    if abs(steps*dt-seconds) > 1e-8:
        raise ValueError("Training time limit must align to control steps")
    return steps


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--training-episode-seconds", type=float, default=12.)
    args, rest = parser.parse_known_args()
    output = Path(rest[rest.index("--output")+1])
    if output.exists():
        raise ValueError("Use a fresh output directory")
    training_horizon(args.training_episode_seconds, .05)
    original = mixture.runner.train.train

    def train(*values, **kwargs):
        if kwargs["episode_length"] != 800 or kwargs.get("action_repeat", 1) != 1:
            raise ValueError("Expected the original 800-control-step training prototype")
        steps = training_horizon(args.training_episode_seconds, kwargs["environment"].dt)
        kwargs["episode_length"] = steps
        metadata = dict(training_episode_steps=steps, training_episode_seconds=args.training_episode_seconds,
            evaluation_steps=800, evaluation_seconds=40, push_start_sec=10., push_duration_sec=.2,
            reward_changed=False, physics_changed=False, observation_changed=False,
            truncation="existing Brax time-limit mask, not a physical failure or extra drop penalty",
            reset="original full random reset; no saved success-state bank",
            domain_fractions=[.25]*4, optimizer_and_budget_unchanged=True,
            event_density_ceiling_relative_to_40s=800/steps,
            event_density_is_not_actual_event_count=True, source_sha256=digest(Path(__file__)))
        write_json(output/"event_dense_config.json", metadata)
        path = output/"s14_config.json"
        config = json.loads(path.read_text())
        config["training_time_limit_override"] = metadata
        write_json(path, config)
        return original(*values, **kwargs)

    mixture.runner.train.train = train
    sys.argv = [sys.argv[0], *rest]
    try:
        mixture.main()
    finally:
        mixture.runner.train.train = original


if __name__ == "__main__":
    main()
