"""Check the frozen-policy loss independently of expensive physics rollouts."""

from types import SimpleNamespace
import unittest

import jax
import jax.numpy as jp
import numpy as np
from brax.training.agents.ppo.losses import PPONetworkParams

from run_s14_policy_anchor import anchored_loss
from run_s09_bc_trust import with_std
from train_orca_matched import initialize_matched


class AnchorTests(unittest.TestCase):
    def test_exact_initial_match_and_critic_gradient_unchanged(self):
        net, teacher = initialize_matched(SimpleNamespace(arm="residual"), 41, .1)
        data = SimpleNamespace(observation=dict(state=jp.ones((4, 8, 123))))
        params = PPONetworkParams(policy=teacher[1], value=jp.array([2.]))

        def original(p, *args, **kwargs):
            value = jp.sum(p.value**2)
            return value, dict(total_loss=value)

        loss = anchored_loss(original, teacher, .01)
        def evaluate(p):
            return loss(p, teacher[0], data, jax.random.PRNGKey(1), ppo_network=net)
        value, metrics = evaluate(params)
        self.assertAlmostEqual(float(value), 4., places=6)
        self.assertAlmostEqual(float(metrics["initial_policy_kl"]), 0., places=6)
        self.assertNotIn("bc_teacher_kl", metrics)
        grads = jax.grad(lambda p:evaluate(p)[0])(params)
        np.testing.assert_allclose(grads.value, [4.])
        for leaf in jax.tree_util.tree_leaves(grads.policy):
            np.testing.assert_allclose(leaf, 0., atol=1e-6)
        changed = params.replace(policy=with_std(teacher, .2)[1])
        value, metrics = evaluate(changed)
        expected = 17*(.5*(.5**2-1)-np.log(.5))
        self.assertAlmostEqual(float(metrics["initial_policy_kl"]), expected, places=4)
        self.assertAlmostEqual(float(value), 4+.01*expected, places=5)
        np.testing.assert_allclose(jax.grad(lambda p:evaluate(p)[0])(changed).value, [4.])

    def test_invalid_weight_rejected(self):
        for weight in (-1., 0., np.nan, np.inf):
            with self.assertRaises(ValueError):
                anchored_loss(None, None, weight)


if __name__ == "__main__":
    unittest.main()
