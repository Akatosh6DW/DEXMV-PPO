"""Check selective score gradients without changing the control trajectories."""

from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jp
import numpy as np
from brax.training.types import Transition
from brax.training.agents.ppo import losses

from run_s14_active_actor import AppliedMotionGain, GAIN, active_actor_loss
from run_s14_job import make_env, runner
from run_s14_latched_motion import LatchedMotionResidual
from run_s14_mixture import balanced_wrap
from run_s14_phase_guard import load_base


class ActiveActorLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net, params = runner.initialize_matched(SimpleNamespace(arm="residual"), 17, .1)
        cls.normalizer = params[0]
        cls.params = losses.PPONetworkParams(policy=params[1], value=params[2])
        key = jax.random.PRNGKey(71)
        obs = dict(state=jax.random.normal(key, (4, 8, 123)),
            privileged_state=jax.random.normal(key, (4, 8, 140)))
        logits = cls.net.policy_network.apply(cls.normalizer, cls.params.policy, obs)
        distribution = cls.net.parametric_action_distribution
        raw = distribution.sample_no_postprocessing(logits, key)
        cls.data = Transition(observation=obs, next_observation=obs,
            action=distribution.postprocess(raw), reward=jax.random.normal(key, (4, 8)),
            discount=jp.ones((4, 8)), extras=dict(
                policy_extras=dict(raw_action=raw, log_prob=distribution.log_prob(logits, raw),
                    distribution_params=logits),
                state_extras=dict(truncation=jp.zeros((4, 8)), **{GAIN:jp.ones((4, 8))})))

    def evaluate(self, params, data, masked):
        function = active_actor_loss(losses.compute_ppo_loss) if masked else losses.compute_ppo_loss
        return function(params, self.normalizer, data, jax.random.PRNGKey(18),
            ppo_network=self.net, discounting=.99, entropy_cost=1e-4)

    def test_all_enabled_matches_brax_loss_and_gradients(self):
        a, ga = jax.value_and_grad(lambda p:self.evaluate(p, self.data, False)[0])(self.params)
        b, gb = jax.value_and_grad(lambda p:self.evaluate(p, self.data, True)[0])(self.params)
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)
        for x,y in zip(jax.tree_util.tree_leaves(ga), jax.tree_util.tree_leaves(gb)):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6)

    def test_disabled_actor_has_zero_gradient_but_critic_is_unchanged(self):
        data = self.data._replace(extras=dict(self.data.extras,
            state_extras=dict(self.data.extras["state_extras"], **{GAIN:jp.zeros((4, 8))})))
        gradient = jax.grad(lambda p:self.evaluate(p, data, True)[0])(self.params)
        original = jax.grad(lambda p:self.evaluate(p, data, False)[0])(self.params)
        for leaf in jax.tree_util.tree_leaves(gradient.policy):
            np.testing.assert_array_equal(leaf, 0)
        for x,y in zip(jax.tree_util.tree_leaves(gradient.value), jax.tree_util.tree_leaves(original.value)):
            np.testing.assert_array_equal(x, y)
        self.assertGreater(sum(float(jp.linalg.norm(x)) for x in jax.tree_util.tree_leaves(gradient.value)), 0)
        _, metrics = self.evaluate(self.params, data, True)
        self.assertEqual(float(metrics["actor_active_fraction"]), 0)

    def test_half_enabled_keeps_full_batch_denominator(self):
        half = jp.broadcast_to(jp.array([0., 1., 0., 1.])[:,None], (4, 8))
        def data(mask):
            return self.data._replace(extras=dict(self.data.extras,
                state_extras=dict(self.data.extras["state_extras"], **{GAIN:mask})))
        a, ma = self.evaluate(self.params, data(half), True)
        b, mb = self.evaluate(self.params, data(1-half), True)
        c, mc = self.evaluate(self.params, self.data, False)
        np.testing.assert_allclose(a+b-ma["v_loss"], c, rtol=1e-6, atol=1e-6)
        self.assertEqual(float(ma["actor_active_fraction"]), .5)
        self.assertEqual(float(mb["actor_active_fraction"]), .5)


class AppliedGainTests(unittest.TestCase):
    def test_autoreset_records_executed_gain_not_reset_latch(self):
        inp = runner.ROOT/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        base = load_base(inp/"initialization/params.pkl", inp)
        domains = [LatchedMotionResidual(make_env("S07", inp/"model.xml", "residual",
            inp/"reference.npz", condition=c), base)
            for c in ("nominal", "friction60", "push960", "mass200")]
        plain = balanced_wrap(domains[0], domains=domains, episode_length=1)
        recorded = AppliedMotionGain(plain)
        keys = jax.random.split(jax.random.PRNGKey(142202), 4)
        states = [e.reset(keys) for e in (plain, recorded)]
        states = [s.replace(info=dict(s.info, motion_latch=jp.ones(4)*.5)) for s in states]
        states = [jax.jit(e.step)(s, jp.zeros((4,17))) for e,s in zip((plain,recorded),states)]
        np.testing.assert_array_equal(states[1].done, 1)
        np.testing.assert_array_equal(states[1].info["motion_latch"], 0)
        np.testing.assert_array_equal(states[1].info[GAIN], .5)
        for x,y in zip(jax.tree_util.tree_leaves(states[0].data), jax.tree_util.tree_leaves(states[1].data)):
            np.testing.assert_array_equal(x,y)
        for field in ("obs", "reward", "done", "metrics"):
            for x,y in zip(jax.tree_util.tree_leaves(getattr(states[0],field)),
                           jax.tree_util.tree_leaves(getattr(states[1],field))):
                np.testing.assert_array_equal(x,y)
        from brax.training import acting
        state = states[1].replace(info=dict(states[1].info, motion_latch=jp.ones(4)*.5))
        def policy(obs, key):
            return jp.zeros((4,17)), {}
        _, transitions = acting.generate_unroll(recorded, state, policy,
            jax.random.PRNGKey(18), 2, extra_fields=(GAIN,))
        np.testing.assert_array_equal(transitions.extras["state_extras"][GAIN][0], .5)
        np.testing.assert_array_equal(transitions.extras["state_extras"][GAIN][1], 0)


if __name__ == "__main__":
    unittest.main()
