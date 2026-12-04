"""Test contact-margin reward on the existing four-condition distribution."""

import argparse
import json
import math
from pathlib import Path
import sys

import run_s14_condition_mixture as mixture
from run_s14_pad_margin import PadMarginReward
from s13_runtime import digest, write_json


def margin_domains(factory, weight, *args, **kwargs):
    if not math.isfinite(weight) or not 0 < weight <= 20:
        raise ValueError("Margin weight must be finite and in (0,20]")
    return [PadMarginReward(env, weight) for env in factory(*args, **kwargs)]


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--margin-weight", type=float, default=5.)
    args, rest = parser.parse_known_args()
    if not math.isfinite(args.margin_weight) or not 0 < args.margin_weight <= 20:
        parser.error("Margin weight must be finite and in (0,20]")
    output = Path(rest[rest.index("--output") + 1])
    if output.exists():
        parser.error("Use a fresh output directory")
    original = mixture.make_condition_domains
    original_train = mixture.runner.train.train

    def domains(*values, **kwargs):
        result = margin_domains(original, args.margin_weight, *values, **kwargs)
        write_json(output / "condition_margin_config.json", dict(
            weight=args.margin_weight, training_domains=list(mixture.CONDITIONS),
            reward="base reward + weight*dt*min_finger_load_weighted_quality",
            measured_at="last native substep; success audited over every substep",
            gate="released and alive and clean; no binary pad-pair gate",
            training_reward_augmented=True, evaluation_reward_augmented=False,
            success_criteria_changed=False, observations_changed=False,
            physics_changed=False, deployment_wrapper_required=False,
            control="same four conditions with no margin reward",
            source_sha256=digest(Path(__file__)),
            reward_helper_sha256=digest(Path(__file__).with_name("run_s14_pad_margin.py"))))
        return result

    def train(*values, **kwargs):
        meta_path = output / "condition_mixture_config.json"
        meta = json.loads(meta_path.read_text())
        meta.update(reward_changed=True, reward_augmentation="condition_margin_config.json")
        write_json(meta_path, meta)
        config_path = output / "s14_config.json"
        config = json.loads(config_path.read_text())
        config.update(training_environment_override=meta,
                      reward="historical plus contact margin in all four training domains")
        write_json(config_path, config)
        return original_train(*values, **kwargs)

    mixture.make_condition_domains = domains
    mixture.runner.train.train = train
    sys.argv = [sys.argv[0], *rest]
    try:
        mixture.main()
    finally:
        mixture.make_condition_domains = original
        mixture.runner.train.train = original_train


if __name__ == "__main__":
    main()
