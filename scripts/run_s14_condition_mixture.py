"""Balanced on-policy training in four conditions, without domain labels in observations."""

import argparse
import functools
import json
from pathlib import Path
import sys

import jax.numpy as jp

import run_s14_critic as training
from run_s14_job import CONDITIONS, make_env, runner
from run_s14_mixture import balanced_wrap
from run_s14_workspace import WorkspaceTraining
from mujoco_playground._src import wrapper
from s13_runtime import digest, write_json


class ConditionLabel(wrapper.Wrapper):
    def __init__(self, env, domain_id):
        super().__init__(env)
        self.domain_id = int(domain_id)

    def label(self, state):
        return state.replace(metrics=dict(state.metrics, training_domain_id=jp.float32(self.domain_id)))

    def reset(self, key):
        return self.label(self.env.reset(key))

    def step(self, state, action):
        return self.label(self.env.step(state, action))


def make_condition_domains(task, inp, *, pad_shaping, height_weight, radius):
    return [ConditionLabel(WorkspaceTraining(make_env(task, inp/"model.xml", "residual",
        inp/"reference.npz", condition=name, pad_shaping=pad_shaping,
        height_weight=height_weight), radius), i) for i, name in enumerate(CONDITIONS)]


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--task", choices=("S07",), default="S07")
    p.add_argument("--train-condition", choices=tuple(CONDITIONS), default="push960")
    args, rest = p.parse_known_args()
    if args.train_condition != "push960" or "--train-friction" in rest:
        p.error("Four-condition training replaces the single push prototype; no friction override")
    rest.extend(["--train-condition", "push960", "--task", args.task])
    def value(flag):
        return rest[rest.index(flag)+1]
    inp, output = Path(value("--input")), Path(value("--output"))
    original = runner.train.train

    def train(*values, **kwargs):
        old = kwargs["environment"]
        domains = make_condition_domains(value("--task"), inp, pad_shaping=old.pad_shaping,
            height_weight=old.height_weight, radius=old.radius)
        if kwargs["num_envs"] % 4 or kwargs["num_eval_envs"] % 4:
            raise ValueError("Training/evaluation batches must divide into four domains")
        kwargs["environment"] = domains[0]
        kwargs["wrap_env_fn"] = functools.partial(balanced_wrap, domains=domains)
        meta = dict(conditions=CONDITIONS, order=list(CONDITIONS), fixed_domain_banks=True,
            environments_per_domain=kwargs["num_envs"]//4, transitions_fraction_per_domain=.25,
            physical_models_independent=True, domain_label_in_actor=False, domain_label_in_critic=False,
            reward_changed=False, source_sha256=digest(Path(__file__)))
        write_json(output/"condition_mixture_config.json", meta)
        config = json.loads((output/"s14_config.json").read_text())
        config.update(train_condition="balanced_four_conditions", train_friction_scale=None,
                      training_environment_override=meta)
        write_json(output/"s14_config.json", config)
        return original(*values, **kwargs)

    runner.train.train = train
    sys.argv = [sys.argv[0], *rest]
    try:
        training.main()
    finally:
        runner.train.train = original


if __name__ == "__main__":
    main()
