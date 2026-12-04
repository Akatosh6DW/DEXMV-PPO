"""Anchor residual-policy finetuning to its frozen initialization on fresh states."""

import argparse
import math
from pathlib import Path
import sys

from brax.training.agents.ppo import losses

import run_s14_critic as training
from run_s14_job import runner
from run_s09_bc_trust import trusted_loss
from s13_runtime import digest, write_json


def anchored_loss(original, teacher, weight):
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("Anchor weight must be positive and finite")
    wrapped = trusted_loss(original, teacher, weight)

    def loss(*args, **kwargs):
        value, metrics = wrapped(*args, **kwargs)
        metrics = dict(metrics)
        # The teacher is a pretrained residual policy, not a new BC teacher.
        metrics["initial_policy_kl"] = metrics.pop("bc_teacher_kl")
        metrics["initial_policy_penalty"] = metrics.pop("bc_teacher_penalty")
        return value, metrics

    return loss


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--anchor-weight", type=float, required=True)
    args, rest = parser.parse_known_args()
    if not math.isfinite(args.anchor_weight) or args.anchor_weight <= 0:
        parser.error("Anchor weight must be positive and finite")
    output = Path(rest[rest.index("--output")+1])
    original_train, original_loss = runner.train.train, losses.compute_ppo_loss

    def train(*values, **kwargs):
        teacher = kwargs["restore_params"]
        if teacher is None or kwargs.get("normalize_observations", False):
            raise ValueError("The controlled anchor requires frozen initialization and unnormalized observations")
        losses.compute_ppo_loss = anchored_loss(original_loss, teacher, args.anchor_weight)
        write_json(output/"policy_anchor_config.json", dict(weight=args.anchor_weight,
            direction="KL(initialization || current)", reduction="sum action dimensions, mean fresh states",
            teacher_used_at_inference=False, observations_changed=False, reward_changed=False,
            offline_replay=False, source_sha256=digest(Path(__file__)),
            helper_sha256=digest(Path(__file__).with_name("run_s09_bc_trust.py")),
            interpretation="Additional actor loss; unchanged video-reference plus residual deployment"))
        return original_train(*values, **kwargs)

    runner.train.train = train
    sys.argv = [sys.argv[0], *rest]
    try:
        training.main()
    finally:
        runner.train.train = original_train
        losses.compute_ppo_loss = original_loss


if __name__ == "__main__":
    main()
