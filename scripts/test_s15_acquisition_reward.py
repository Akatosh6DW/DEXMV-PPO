import unittest
import jax
import jax.numpy as jp
import numpy as np
from run_s15_acquisition_reward import AcquisitionReward
from s15_controllers import make_env, runner


class RewardTests(unittest.TestCase):
    def test_only_reward_changes_and_original_window_is_preserved(self):
        inp = runner.ROOT/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        def env():
            return make_env("S07", inp/"model.xml", "residual", inp/"reference.npz")
        plain, shaped = env(), AcquisitionReward(env(), 1.)
        states = [e.reset(jax.random.PRNGKey(164002)) for e in (plain, shaped)]
        steps = [jax.jit(e.step) for e in (plain, shaped)]
        observed_positive = False
        for i in range(65):
            states = [f(s, jp.zeros(17)) for f,s in zip(steps, states)]
            np.testing.assert_array_equal(states[0].data.integration_words, states[1].data.integration_words)
            for key in ("pad_hold_sec", "pad_pair", "substep_penetration", "substep_forbidden"):
                np.testing.assert_array_equal(states[0].metrics[key], states[1].metrics[key])
            addition = float(states[1].metrics["added_acquisition_reward"])
            self.assertAlmostEqual(float(states[1].reward-states[0].reward), addition, places=6)
            observed_positive |= addition > 0
            if i >= 60:
                self.assertEqual(addition, 0.)
        self.assertTrue(observed_positive)


if __name__ == "__main__":
    unittest.main()
