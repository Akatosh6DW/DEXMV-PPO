import unittest

import jax
import jax.numpy as jp
import numpy as np

from run_s16_random_push import (FIRST_STEP, LAST_STEP, RandomPushCylinder,
                                 randomized_force)
from s13_runtime import ROOT
from s15_controllers import make_env


class RandomPushTests(unittest.TestCase):
    def test_reset_schedule_is_repeatable_and_private(self):
        directory = ROOT/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        args = (directory/"model.xml", "residual", directory/"reference.npz")
        varied = RandomPushCylinder(*args)
        fixed = make_env("S07", *args, condition="push960")
        key = jax.random.PRNGKey(170055)
        state = varied.reset(key)
        fixed_state = fixed.reset(key)
        for field in state.obs:
            np.testing.assert_array_equal(state.obs[field], fixed_state.obs[field])
        self.assertEqual(state.info["s16_push_start"], varied.reset(key).info["s16_push_start"])
        self.assertLessEqual(FIRST_STEP, state.info["s16_push_start"])
        self.assertLessEqual(state.info["s16_push_start"], LAST_STEP)

        # Identical timing makes the new and original environments use the
        # same force, physical step, reward, and observations.
        step = jp.int32(200)
        state = state.replace(info=dict(state.info, step=step, s16_push_start=step))
        fixed_state = fixed_state.replace(info=dict(fixed_state.info, step=step))
        action = jp.zeros(varied.action_size)
        after = varied.step(state, action)
        original = fixed.step(fixed_state, action)
        np.testing.assert_array_equal(after.data.integration_words, original.data.integration_words)
        np.testing.assert_array_equal(after.info["applied_push"], after.data.external_force)
        np.testing.assert_array_equal(after.reward, original.reward)
        for field in state.obs:
            np.testing.assert_array_equal(after.obs[field], original.obs[field])

    def test_exactly_four_control_intervals(self):
        direction = jp.array([0., -1., 0.])
        force = jax.vmap(lambda step: randomized_force(step, 179, direction))(jp.arange(176, 186))
        np.testing.assert_allclose(np.linalg.norm(force, axis=1), [0, 0, 0, 9.6, 9.6, 9.6, 9.6, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
