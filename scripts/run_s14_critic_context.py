"""Four-domain PPO with simulator context restricted to the training critic.

The deployed actor remains the same 123-input video-residual controller.
This is a privileged-input ablation, not a reproduction of an entire paper.
"""

import copy
import json
from pathlib import Path
import pickle
import sys

import jax
import jax.numpy as jp
import numpy as np

import run_s14_condition_mixture as mixture
import run_s14_job as job
from run_s14_phase_guard import load_base
from mujoco_playground._src import wrapper
from s13_runtime import digest, write_json


CONTEXT = ["friction_scale_minus_one", "mass_scale_minus_one", "push_force_div_9_6"]
BASE_INITIALIZE = job.runner.initialize_matched


class CriticContext(wrapper.Wrapper):
    critic_observation_dim = 143

    def __init__(self, env, condition):
        super().__init__(env)
        spec = job.CONDITIONS[condition]
        self.context = jp.array([spec["friction"]-1, spec["mass"]-1,
                                 spec["push"]/9.6], dtype=jp.float32)

    @property
    def observation_size(self):
        return dict(state=(123,), privileged_state=(143,))

    def augment(self, state):
        if state.obs["privileged_state"].shape != (140,):
            raise ValueError("Context must be appended exactly once to the 140-input critic")
        return state.replace(obs=dict(state.obs, privileged_state=jp.concatenate(
            [state.obs["privileged_state"], self.context])))

    def reset(self, key):
        return self.augment(self.env.reset(key))

    def step(self, state, action):
        base = state.replace(obs=dict(state.obs, privileged_state=state.obs["privileged_state"][:140]))
        return self.augment(self.env.step(base, action))


def extend_critic(params):
    """Preserve all actor leaves; new critic connections initially contribute zero."""
    stats, actor, critic = copy.deepcopy(params)
    kernel = jp.asarray(critic["params"]["hidden_0"]["kernel"])
    if kernel.shape != (140, 128):
        raise ValueError("Expected the existing 140 x 128 critic input kernel")
    critic["params"]["hidden_0"]["kernel"] = jp.pad(kernel, ((0, 3), (0, 0)))
    fields = {}
    for field, fill in (("mean", 0.), ("std", 1.), ("summed_variance", 0.)):
        values = dict(getattr(stats, field))
        if values["privileged_state"].shape != (140,):
            raise ValueError("Unexpected critic normalization shape")
        values["privileged_state"] = jp.pad(jp.asarray(values["privileged_state"]), (0, 3),
                                            constant_values=fill)
        fields[field] = values
    return stats.replace(**fields), actor, critic


def initialize_context(env, seed, std):
    _, params = BASE_INITIALIZE(env, seed, std)
    net = job.runner.network_factory(observation_size=dict(state=(123,), privileged_state=(143,)),
                                     action_size=17)
    return net, extend_critic(params)


def prepare_checkpoint(checkpoint, inp, destination):
    params = load_base(checkpoint, inp)
    extended = jax.device_get(extend_critic(params))
    if not all(np.isfinite(x).all() for x in jax.tree_util.tree_leaves(extended)):
        raise ValueError("Nonfinite initialization")
    destination.mkdir(parents=True, exist_ok=False)
    target = destination/"params.pkl"
    target.write_bytes(pickle.dumps(extended))
    write_json(destination/"run_config.json", dict(method="residual", actor_dim=123, critic_dim=143,
        model_sha256=digest(inp/"model.xml"), reference_sha256=digest(inp/"reference.npz"),
        parent_checkpoint=str(checkpoint.resolve()), parent_checkpoint_sha256=digest(checkpoint),
        conversion="critic input rows padded with zeros; actor copied unchanged", context=CONTEXT,
        normalization_enabled=False, source_sha256=digest(Path(__file__))))
    return target


def main():
    rest = sys.argv[1:]
    def value(flag):
        return rest[rest.index(flag)+1]
    output, inp = Path(value("--output")), Path(value("--input"))
    if output.exists():
        raise ValueError("Use a fresh output directory")
    checkpoint = Path(value("--checkpoint"))
    converted = prepare_checkpoint(checkpoint, inp, output.with_name(output.name+"_initialization"))
    rest[rest.index("--checkpoint")+1] = str(converted)
    original_factory, original_mixture_factory = job.make_env, mixture.make_env
    original_init, original_train = job.runner.initialize_matched, job.runner.train.train

    def factory(*args, **kwargs):
        if kwargs.get("friction_override") is not None:
            raise ValueError("Use exactly the four predeclared domains")
        return CriticContext(original_factory(*args, **kwargs), kwargs.get("condition", "nominal"))

    def train(*args, **kwargs):
        if kwargs["normalize_observations"]:
            raise ValueError("Transferred observation statistics require normalization disabled")
        meta = dict(context=CONTEXT, actor_dim=123, critic_dim=143,
            actor_privileged_input=False, deployment_requires_context=False,
            future_disturbance_condition_is_critic_only=True, reward_changed=False,
            parent_checkpoint_sha256=digest(checkpoint), converted_checkpoint_sha256=digest(converted),
            source_sha256=digest(Path(__file__)), observation_normalization=False,
            inference="same video reference plus .08*tanh(actor); critic not evaluated")
        write_json(output/"critic_context_config.json", meta)
        path = output/"condition_mixture_config.json"
        mixture_config = json.loads(path.read_text())
        mixture_config.update(domain_label_in_critic=True, critic_context_features=CONTEXT)
        write_json(path, mixture_config)
        for name in ("run_config.json", "s14_config.json"):
            path = output/name
            config = json.loads(path.read_text())
            config["critic_context"] = meta
            if name == "s14_config.json":
                config["training_environment_override"] = mixture_config
            write_json(path, config)
        return original_train(*args, **kwargs)

    job.make_env = mixture.make_env = factory
    job.runner.initialize_matched = initialize_context
    job.runner.train.train = train
    sys.argv = [sys.argv[0], *rest]
    try:
        mixture.main()
    finally:
        job.make_env, mixture.make_env = original_factory, original_mixture_factory
        job.runner.initialize_matched, job.runner.train.train = original_init, original_train


if __name__ == "__main__":
    main()
