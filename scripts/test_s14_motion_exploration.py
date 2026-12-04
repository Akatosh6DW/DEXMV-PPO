"""A wider new-branch distribution must preserve means and valid PPO density."""

from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jp
import numpy as np

from run_s14_job import runner
from run_s14_motion_exploration import scale_factory


class MotionExplorationTests(unittest.TestCase):
    def test_only_scale_changes_not_policy_or_critic_or_deterministic_actions(self):
        net, params = runner.initialize_matched(SimpleNamespace(arm="residual"), 142204, .1)
        larger = scale_factory(lambda:net, 3.)()
        self.assertIs(larger.policy_network, net.policy_network)
        self.assertIs(larger.value_network, net.value_network)
        obs = dict(state=jax.random.normal(jax.random.PRNGKey(1), (8,123)),
            privileged_state=jp.zeros((8,140)))
        logits = net.policy_network.apply(params[0], params[1], obs)
        a, b = [n.parametric_action_distribution for n in (net, larger)]
        np.testing.assert_array_equal(a.mode(logits), b.mode(logits))
        np.testing.assert_array_equal(a.create_dist(logits).loc, b.create_dist(logits).loc)
        np.testing.assert_allclose(b.create_dist(logits).scale, 3*a.create_dist(logits).scale, atol=1e-7)
        key = jax.random.PRNGKey(2)
        x, y = [d.sample_no_postprocessing(logits, key) for d in (a,b)]
        loc = a.create_dist(logits).loc
        np.testing.assert_allclose(y-loc, 3*(x-loc), rtol=1e-5, atol=2e-7)
        self.assertLessEqual(float(jp.abs(b.postprocess(y)).max()), 1.)
        lp = b.log_prob(logits, y)
        self.assertTrue(np.isfinite(lp).all())
        gradient = jax.grad(lambda l:b.log_prob(l,y).mean())(logits)
        self.assertTrue(np.isfinite(gradient).all())
        # PPO's behavior likelihood and recomputed likelihood must use this
        # same distribution; the on-policy ratio is one before optimization.
        np.testing.assert_array_equal(jp.exp(b.log_prob(logits,y)-lp), jp.ones(8))

    def test_factor_one_is_exact_and_invalid_or_double_scaling_is_rejected(self):
        net, _ = runner.initialize_matched(SimpleNamespace(arm="residual"), 142204, .1)
        same = scale_factory(lambda:net, 1.)()
        logits, key = jp.zeros((4,34)), jax.random.PRNGKey(4)
        a, b = [n.parametric_action_distribution for n in (net,same)]
        np.testing.assert_array_equal(a.sample(logits,key),b.sample(logits,key))
        for factor in (0., .5, 3.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                scale_factory(lambda:net, factor)
        scaled = scale_factory(lambda:net, 3.)()
        with self.assertRaises(ValueError):
            scale_factory(lambda:scaled, 3.)()


if __name__ == "__main__":
    unittest.main()
