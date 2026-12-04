"""Single-variable initial exploration change on the repaired S14 PPO runner."""

import argparse
import json
from pathlib import Path
import sys

import run_s14_transition as transition
from run_s09_bc_trust import with_std
from s13_runtime import digest, write_json


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--initial-exploration-std", type=float, required=True)
    args, rest = parser.parse_known_args()
    if not .001 < args.initial_exploration_std <= .3:
        parser.error("Exploration must be in (.001, .3]")
    output = Path(rest[rest.index("--output") + 1])
    original = transition.job.runner.train.train

    def train(*values, **kwargs):
        kwargs["restore_params"] = with_std(kwargs["restore_params"], args.initial_exploration_std)
        metadata = dict(initial_pre_tanh_std=args.initial_exploration_std,
            physical_small_action_std_rad=.08 * args.initial_exploration_std,
            mean_preserved=True, critic_preserved=True, std_learned_after_initialization=True,
            source_sha256=digest(Path(__file__)),
            helper_sha256=digest(Path(__file__).with_name("run_s09_bc_trust.py")))
        write_json(output / "exploration_config.json", metadata)
        config = json.loads((output / "s14_config.json").read_text())
        config.update(inherited_exploration=False, exploration_override=metadata)
        write_json(output / "s14_config.json", config)
        return original(*values, **kwargs)

    transition.job.runner.train.train = train
    sys.argv = [sys.argv[0], *rest]
    try:
        transition.main()
    finally:
        transition.job.runner.train.train = original


if __name__ == "__main__":
    main()
