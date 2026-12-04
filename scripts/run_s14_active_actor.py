"""Remove actor gradients from decisions whose motion correction is disabled.

The critic, GAE, full-batch normalization, action composition and physical
rollouts stay unchanged. This is an independent latched-motion training trial.
"""

import inspect
from pathlib import Path
import sys

import jax
import jax.numpy as jp
from brax.training import acting
from brax.training.agents.ppo import losses

import run_s14_latched_motion as training
from run_s14_job import runner
from mujoco_playground._src import wrapper
from s13_runtime import digest, write_json


GAIN = "s14_applied_motion_gain"


class AppliedMotionGain(wrapper.Wrapper):
    """Read the just-executed gain, including transitions that autoreset."""

    def reset(self, key):
        state = self.env.reset(key)
        return state.replace(info=dict(state.info, **{GAIN:jp.zeros_like(state.done)}))

    def step(self, state, action):
        inner = state.replace(info={key:value for key,value in state.info.items() if key != GAIN})
        nxt = self.env.step(inner, action)
        # Autoreset clears the next episode's latch, but not transition metrics.
        return nxt.replace(info=dict(nxt.info, **{GAIN:nxt.metrics["motion_gate"]}))


def active_actor_loss(original):
    signature = inspect.signature(original)

    def loss(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        c = bound.arguments
        _, metrics = original(*args, **kwargs)
        data = jax.tree_util.tree_map(lambda x:jp.swapaxes(x, 0, 1), c["data"])
        mask = jax.lax.stop_gradient((data.extras["state_extras"][GAIN] > 0).astype(jp.float32))
        net, params, normalizer = c["ppo_network"], c["params"], c["normalizer_params"]
        logits = net.policy_network.apply(normalizer, params.policy, data.observation)
        value = net.value_network.apply(normalizer, params.value, data.observation)
        terminal = jax.tree_util.tree_map(lambda x:x[-1], data.next_observation)
        bootstrap = net.value_network.apply(normalizer, params.value, terminal)
        truncation = data.extras["state_extras"]["truncation"]
        _, advantage = losses.compute_gae(truncation=truncation,
            termination=(1-data.discount)*(1-truncation),
            rewards=data.reward*c["reward_scaling"], values=value, bootstrap_value=bootstrap,
            lambda_=c["gae_lambda"], discount=c["discounting"])
        if c["normalize_advantage"]:
            advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
        distribution = net.parametric_action_distribution
        log_prob = distribution.log_prob(logits, data.extras["policy_extras"]["raw_action"])
        ratio = jp.exp(log_prob-data.extras["policy_extras"]["log_prob"])
        surrogate = jp.minimum(ratio*advantage,
            jp.clip(ratio, 1-c["clipping_epsilon"], 1+c["clipping_epsilon"])*advantage)
        # Keep the original full-batch denominator; do not increase actor LR
        # implicitly by renormalizing a sparse set of enabled decisions.
        policy_loss = -jp.mean(mask*surrogate)
        entropy_loss = -c["entropy_cost"]*jp.mean(mask*distribution.entropy(logits, c["rng"]))
        total = metrics["v_loss"]+policy_loss+entropy_loss
        return total, dict(metrics, total_loss=total, policy_loss=policy_loss,
            entropy_loss=entropy_loss, actor_active_fraction=mask.mean(),
            inactive_surrogate_rms=jp.sqrt(jp.mean(((1-mask)*surrogate)**2)))

    return loss


def main():
    output = Path(sys.argv[sys.argv.index("--output")+1])
    original_train, original_loss = runner.train.train, losses.compute_ppo_loss
    original_unroll = acting.generate_unroll

    def unroll(*args, **kwargs):
        fields = kwargs.get("extra_fields", ())
        if "truncation" in fields:
            kwargs["extra_fields"] = tuple(fields)+(GAIN,)
        return original_unroll(*args, **kwargs)

    def train(*args, **kwargs):
        if kwargs.get("action_repeat", 1) != 1:
            raise ValueError("Applied-action masking requires one control step per transition")
        original_wrap = kwargs["wrap_env_fn"]

        def wrap(env, **options):
            return AppliedMotionGain(original_wrap(env, **options))

        kwargs["wrap_env_fn"] = wrap
        losses.compute_ppo_loss = active_actor_loss(original_loss)
        acting.generate_unroll = unroll
        write_json(output/"active_actor_config.json", dict(
            actor_mask="just-executed motion gain > 0", mask_field=GAIN,
            mask_policy_surrogate=True, mask_entropy=True, mask_critic=False,
            denominator="all sampled transitions, not active count",
            advantage_normalization="unchanged full batch",
            adam_momentum_reset_on_inactive_batch=False, optimizer_steps_skipped=False,
            reward_changed=False, physics_changed=False, inference_changed=False,
            reset_transition_gain_preserved=True, future_information_used=False,
            source_sha256=digest(Path(__file__)),
            brax_losses_sha256=digest(Path(losses.__file__)),
            brax_acting_sha256=digest(Path(acting.__file__))))
        return original_train(*args, **kwargs)

    runner.train.train = train
    try:
        training.main()
    finally:
        runner.train.train = original_train
        losses.compute_ppo_loss = original_loss
        acting.generate_unroll = original_unroll


if __name__ == "__main__":
    main()
