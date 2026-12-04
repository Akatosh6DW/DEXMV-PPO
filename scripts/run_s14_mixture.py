"""Balanced friction domains with independent native models and fixed env banks.

Half the parallel environments remain in each domain across full resets. This
balances sampled transitions, rather than only the number of episode resets.
"""

import argparse
import functools
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jp
from brax.envs.wrappers import training as brax_wrapper

import run_s14_critic as training
from run_s14_job import CONDITIONS, make_env, runner
from run_s14_workspace import WorkspaceTraining
from run_s09_transition_ppo import CaptureTransition, RestoreTransition
from mujoco_playground._src import wrapper
from s13_runtime import digest, write_json


class DomainLabel(wrapper.Wrapper):
    def __init__(self, env, friction):
        super().__init__(env)
        self.friction = float(friction)

    def label(self, state):
        return state.replace(metrics=dict(state.metrics, training_friction=jp.float32(self.friction)))

    def reset(self, key):
        return self.label(self.env.reset(key))

    def step(self, state, action):
        return self.label(self.env.step(state, action))


class BalancedDomainBatch(wrapper.Wrapper):
    def __init__(self, domains):
        if len(domains) < 2:
            raise ValueError("Need at least two independent domains")
        super().__init__(domains[0])
        self.domains = tuple(domains)

    def size(self, n):
        if n % len(self.domains):
            raise ValueError("Batch size must be divisible by the number of domains")
        return n // len(self.domains)

    def reset(self, keys):
        size = self.size(keys.shape[0])
        states = [jax.vmap(env.reset)(keys[i*size:(i+1)*size]) for i, env in enumerate(self.domains)]
        return jax.tree_util.tree_map(lambda *parts: jp.concatenate(parts), *states)

    def step(self, state, action):
        size = self.size(action.shape[0])
        states = []
        for i, env in enumerate(self.domains):
            subset = jax.tree_util.tree_map(lambda x: x[i*size:(i+1)*size], state)
            states.append(jax.vmap(env.step)(subset, action[i*size:(i+1)*size]))
        return jax.tree_util.tree_map(lambda *parts: jp.concatenate(parts), *states)


def balanced_wrap(env, *, domains, episode_length=800, action_repeat=1,
                  randomization_fn=None, vision=False, full_reset=True, **kwargs):
    if randomization_fn is not None or vision or not full_reset:
        raise ValueError("Balanced native domains require full resets without MJX randomization/vision")
    if kwargs and set(kwargs) != {"num_vision_envs"}:
        raise ValueError("Unexpected wrapper options: " + str(kwargs))
    if env is not domains[0]:
        raise ValueError("The environment prototype must be the first domain")
    batch = BalancedDomainBatch(domains)
    episodes = brax_wrapper.EpisodeWrapper(batch, episode_length, action_repeat)
    auto = wrapper.BraxAutoResetWrapper(CaptureTransition(episodes), full_reset=True)
    return RestoreTransition(auto)


def make_domains(task, inp, frictions, *, condition, pad_shaping, height_weight, radius):
    return [DomainLabel(WorkspaceTraining(make_env(task, inp/"model.xml", "residual",
        inp/"reference.npz", condition=condition, friction_override=friction,
        pad_shaping=pad_shaping, height_weight=height_weight), radius), friction)
        for friction in frictions]


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--mixture-frictions", nargs="+", type=float, required=True)
    p.add_argument("--train-condition", choices=tuple(CONDITIONS), default="nominal")
    args, rest = p.parse_known_args()
    rest.extend(["--train-condition", args.train_condition])
    if len(set(args.mixture_frictions)) != len(args.mixture_frictions) or len(args.mixture_frictions) < 2:
        p.error("Specify at least two distinct friction scales")
    def value(flag):
        return rest[rest.index(flag)+1]
    inp, output = Path(value("--input")), Path(value("--output"))
    task = value("--task")
    original = runner.train.train

    def train(*values, **kwargs):
        old = kwargs["environment"]
        domains = make_domains(task, inp, args.mixture_frictions, condition=args.train_condition,
            pad_shaping=old.pad_shaping, height_weight=old.height_weight, radius=old.radius)
        if kwargs["num_envs"] % len(domains) or kwargs["num_eval_envs"] % len(domains):
            raise ValueError("Training and evaluator batches must divide evenly into domains")
        kwargs["environment"] = domains[0]
        kwargs["wrap_env_fn"] = functools.partial(balanced_wrap, domains=domains)
        metadata = dict(friction_scales=args.mixture_frictions, condition=args.train_condition,
            fixed_domain_banks=True,
            environments_per_domain=kwargs["num_envs"]//len(domains), physics_models_independent=True,
            actor_observation_changed=False, reward_changed=False, source_sha256=digest(Path(__file__)))
        write_json(output/"mixture_config.json", metadata)
        config = json.loads((output/"s14_config.json").read_text())
        config.update(train_condition="balanced_mixture", train_friction_scale=None,
                      training_environment_override=metadata)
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
