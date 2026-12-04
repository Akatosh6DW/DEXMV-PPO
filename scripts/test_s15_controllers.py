"""Action units, fresh initialization, frozen-base parity and force provenance."""

import unittest
import jax
import jax.numpy as jp
import numpy as np

from s15_controllers import (INITIALIZE, DisturbanceCorrection, compose_correction,
    make_env, runner, zero_mean_copy)
from run_s09_transition_ppo import transition_wrap


class CompositionTests(unittest.TestCase):
    def test_same_requested_physical_delta(self):
        low, high = jp.array([-1., -2.]), jp.array([1., 2.])
        for arm in ("pure", "residual"):
            combined, requested, realized = compose_correction(
                jp.zeros(2), jp.array([1., -.5]), .5, arm, low, high)
            np.testing.assert_allclose(requested, [.04, -.02], atol=1e-7)
            np.testing.assert_allclose(realized, requested, atol=1e-7)
            self.assertTrue(np.isfinite(combined).all())

    def test_zero_gate_and_zero_proposal_preserve_parent(self):
        base = jp.linspace(-.9, .9, 17)
        for arm in ("pure", "residual"):
            for proposal, gain in ((jp.ones(17), 0.), (jp.zeros(17), 1.)):
                action, _, actual = compose_correction(base, proposal, gain, arm,
                    -jp.ones(17), jp.ones(17))
                np.testing.assert_array_equal(action, base)
                np.testing.assert_array_equal(actual, jp.zeros(17))

    def test_clipping_is_not_hidden(self):
        _, requested, actual = compose_correction(jp.array([.9]), jp.ones(1), 1.,
            "residual", jp.array([-1.]), jp.array([1.]))
        self.assertAlmostEqual(float(requested[0]), .08, places=6)
        self.assertAlmostEqual(float(actual[0]), .008, places=6)


class PhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inp = runner.ROOT/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"

    def env(self, arm):
        return make_env("S07", self.inp/"model.xml", arm, self.inp/"reference.npz", condition="push960")

    def test_fresh_corrector_identical_across_families(self):
        params = [zero_mean_copy(INITIALIZE(self.env(arm), 16001, .1)[1])
            for arm in ("pure", "residual")]
        for a, b in zip(jax.tree_util.tree_leaves(params[0]), jax.tree_util.tree_leaves(params[1])):
            np.testing.assert_array_equal(a, b)

    def test_zero_correction_matches_parent_physics(self):
        for arm in ("pure", "residual"):
            env = self.env(arm)
            net, params = INITIALIZE(env, 16001, .1)
            composite = DisturbanceCorrection(self.env(arm), params)
            policy = runner.networks.make_inference_fn(net)(params, deterministic=True)
            states = [e.reset(jax.random.PRNGKey(161000)) for e in (env, composite)]
            step = jax.jit(lambda s: env.step(s, policy(s.obs, jax.random.PRNGKey(0))[0]))
            combined_step = jax.jit(lambda s: composite.step(s, jp.zeros(17)))
            for _ in range(210):
                states = [step(states[0]), combined_step(states[1])]
                np.testing.assert_array_equal(states[0].data.integration_words, states[1].data.integration_words)
                np.testing.assert_array_equal(states[0].obs["state"], states[1].obs["state"])
            np.testing.assert_array_equal(states[1].info["correction_realized"], jp.zeros(17))

    def test_auto_reset_clears_latch(self):
        env = self.env("pure")
        _, params = INITIALIZE(env, 16001, .1)
        composite = DisturbanceCorrection(env, params)
        wrapped = transition_wrap(composite, episode_length=1)
        state = wrapped.reset(jax.random.split(jax.random.PRNGKey(16001), 2))
        state = state.replace(info=dict(state.info, motion_latch=jp.ones(2)))
        nxt = jax.jit(wrapped.step)(state, jp.zeros((2, 17)))
        np.testing.assert_array_equal(nxt.info["motion_latch"], np.zeros(2))


if __name__ == "__main__":
    unittest.main()
