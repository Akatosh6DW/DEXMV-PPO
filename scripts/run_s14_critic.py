"""Change only critic Adam learning rate on the workspace-guarded S14 run."""

import argparse
from pathlib import Path
import sys

import run_s14_workspace as workspace
from run_s09_constrained_ppo import OptimizerProxy
from s13_runtime import digest, write_json


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--critic-lr", type=float, required=True)
    args, rest = parser.parse_known_args()
    if not 0 < args.critic_lr <= .001:
        parser.error("Critic rate must lie in (0,.001]")
    output = Path(rest[rest.index("--output") + 1])
    runner = workspace.transition.job.runner
    original_train, original_optax = runner.train.train, runner.train.optax

    def train(*values, **kwargs):
        if kwargs.get("learning_rate_schedule"):
            raise ValueError("Do not combine split Adam and adaptive shared learning rates")
        runner.train.optax = OptimizerProxy(original_optax, args.critic_lr)
        write_json(output / "critic_config.json", dict(actor_lr=kwargs["learning_rate"],
            critic_lr=args.critic_lr, optimizer_reset=True,
            source_sha256=digest(Path(__file__)),
            helper_sha256=digest(Path(__file__).with_name("run_s09_constrained_ppo.py")),
            warmup=False, frozen_teacher_loss=False, offline_ppo_replay=False))
        return original_train(*values, **kwargs)

    runner.train.train = train
    sys.argv = [sys.argv[0], *rest]
    try:
        workspace.main()
    finally:
        runner.train.train = original_train
        runner.train.optax = original_optax


if __name__ == "__main__":
    main()
