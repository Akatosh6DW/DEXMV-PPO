"""Change only training-domain allocation for the latched residual controller.

Four independent environment banks keep the existing batch/reset implementation.
Inference, ordinary PPO loss and all four evaluation conditions are unchanged.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import run_s14_condition_mixture as mixture
import run_s14_latched_motion as training
from s13_runtime import digest, write_json


def validate_order(order):
    if len(order) != 4 or any(name not in mixture.CONDITIONS for name in order):
        raise ValueError("Specify four banks drawn from the registered conditions")
    return tuple(order)


def make_domains(order, task, inp, *, pad_shaping, height_weight, radius):
    # Resolve mixture.make_env at call time: the latched entry installs the
    # same composite controller in every independently constructed domain.
    return [mixture.ConditionLabel(mixture.WorkspaceTraining(mixture.make_env(
        task, inp/"model.xml", "residual", inp/"reference.npz", condition=name,
        pad_shaping=pad_shaping, height_weight=height_weight), radius), i)
        for i, name in enumerate(validate_order(order))]


def metadata(order, num_envs):
    order = validate_order(order)
    if num_envs % len(order):
        raise ValueError("Environment count must divide into four equal banks")
    return dict(conditions=mixture.CONDITIONS, order=list(order), fixed_domain_banks=True,
        environments_per_domain=num_envs//len(order),
        transitions_fraction_per_condition={name:order.count(name)/len(order)
            for name in mixture.CONDITIONS},
        environments_per_condition={name:n*num_envs//len(order) for name,n in Counter(order).items()},
        physical_models_independent=True, domain_label_in_actor=False, domain_label_in_critic=False,
        reward_changed=False, inference_changed=False, ppo_loss_changed=False,
        evaluation_conditions=list(mixture.CONDITIONS), source_sha256=digest(Path(__file__)))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--training-banks", nargs=4, choices=tuple(mixture.CONDITIONS),
        default=["push960"]*4)
    args, rest = parser.parse_known_args()
    order = validate_order(args.training_banks)
    output = Path(rest[rest.index("--output")+1])
    original_factory, original_train = mixture.make_condition_domains, mixture.runner.train.train

    def factory(*values, **kwargs):
        return make_domains(order, *values, **kwargs)

    def train(*values, **kwargs):
        meta = metadata(order, kwargs["num_envs"])
        # The inner four-domain entry wrote its default metadata; replace it
        # before the trainer runs, rather than leave a false 25% mixture record.
        write_json(output/"condition_mixture_config.json", meta)
        write_json(output/"motion_domain_config.json", meta)
        path = output/"s14_config.json"
        config = json.loads(path.read_text())
        config.update(train_condition="explicit_training_banks", training_environment_override=meta)
        write_json(path, config)
        return original_train(*values, **kwargs)

    mixture.make_condition_domains, mixture.runner.train.train = factory, train
    sys.argv = [sys.argv[0], *rest]
    try:
        training.main()
    finally:
        mixture.make_condition_domains, mixture.runner.train.train = original_factory, original_train


if __name__ == "__main__":
    main()
