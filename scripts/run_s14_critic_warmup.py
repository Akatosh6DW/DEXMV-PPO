"""Online PPO value warmup after physical-model transfer, with exact actor freeze.

Warmup transitions count toward the total training budget. Actor Adam moments
are frozen too, so obsolete policy gradients cannot leak into the first update.
This is a PPO-specific hypothesis, not a reproduction of off-policy DAWN.
"""

import argparse
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jp
import optax

import run_s14_workspace as workspace
from s13_runtime import digest, write_json


def delayed_optimizer(inner, warmup_updates):
    if warmup_updates < 0:
        raise ValueError("Negative warmup")

    def init(params):
        return jp.int32(0), inner.init(params)

    def update(grads, state, params=None):
        count, old = state
        updates, new = jax.lax.cond(count < warmup_updates,
            lambda _: (jax.tree_util.tree_map(jp.zeros_like, grads), old),
            lambda _: inner.update(grads, old, params), operand=None)
        return updates, (optax.safe_int32_increment(count), new)

    return optax.GradientTransformation(init, update)


def warmup_adam(actor_rate, critic_rate, warmup_updates):
    def labels(params):
        return params.replace(policy=jax.tree_util.tree_map(lambda _: "actor", params.policy),
                              value=jax.tree_util.tree_map(lambda _: "critic", params.value))
    return optax.multi_transform(dict(
        actor=delayed_optimizer(optax.adam(actor_rate), warmup_updates),
        critic=optax.adam(critic_rate)), labels)


class WarmupProxy:
    def __init__(self, original, critic_rate, updates):
        self.original, self.critic_rate, self.updates = original, critic_rate, updates

    def __getattr__(self, name):
        return getattr(self.original, name)

    def adam(self, learning_rate):
        return warmup_adam(learning_rate, self.critic_rate, self.updates)


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--critic-lr", type=float, required=True)
    p.add_argument("--critic-warmup-steps", type=int, required=True)
    args, rest = p.parse_known_args()
    if not 0 < args.critic_lr <= .001 or args.critic_warmup_steps <= 0:
        p.error("Require positive bounded critic rate and positive warmup steps")
    output = Path(rest[rest.index("--output")+1])
    runner = workspace.transition.job.runner
    original_train, original_optax = runner.train.train, runner.train.optax

    def train(*values, **kwargs):
        if kwargs.get("learning_rate_schedule") or kwargs["normalize_observations"]:
            raise ValueError("Exact policy freeze requires fixed observation statistics and no LR schedule")
        transitions = kwargs["batch_size"]*kwargs["unroll_length"]*kwargs["num_minibatches"]
        if args.critic_warmup_steps % transitions or args.critic_warmup_steps >= kwargs["num_timesteps"]:
            raise ValueError("Warmup must be whole rollout batches, strictly shorter than total budget")
        updates_per_batch = kwargs["num_minibatches"]*kwargs["num_updates_per_batch"]
        updates = args.critic_warmup_steps//transitions*updates_per_batch
        runner.train.optax = WarmupProxy(original_optax, args.critic_lr, updates)
        metadata = dict(actor_lr=kwargs["learning_rate"], critic_lr=args.critic_lr,
            warmup_transitions=args.critic_warmup_steps, warmup_optimizer_updates=updates,
            transitions_per_rollout_batch=transitions, optimizer_updates_per_batch=updates_per_batch,
            total_training_transitions=kwargs["num_timesteps"], warmup_counts_in_total=True,
            actor_parameters_and_adam_moments_frozen=True, critic_restored=True,
            optimizer_reset=True, observation_normalization=False, offline_replay=False,
            source_sha256=digest(Path(__file__)))
        write_json(output/"critic_warmup_config.json", metadata)
        config = json.loads((output/"s14_config.json").read_text())
        config.update(critic_warmup=metadata)
        write_json(output/"s14_config.json", config)
        return original_train(*values, **kwargs)

    runner.train.train = train
    sys.argv = [sys.argv[0], *rest]
    try:
        workspace.main()
    finally:
        runner.train.train, runner.train.optax = original_train, original_optax


if __name__ == "__main__":
    main()
