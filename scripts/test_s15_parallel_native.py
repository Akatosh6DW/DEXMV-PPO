import unittest

import jax
import jax.numpy as jp
import numpy as np

from s15_parallel_native import partition_native
from s13_runtime import ROOT
from s15_controllers import make_env
from s15_disturbances import ScheduledDisturbance


class ParallelNativeTests(unittest.TestCase):
    def test_partition_preserves_state_reward_and_applied_force(self):
        inp = ROOT/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        cylinder = make_env("S07", inp/"model.xml", "residual", inp/"reference.npz", height_weight=5.)
        env = ScheduledDisturbance(cylinder, "triple6")
        cylinder.native.pulses = ((60, 4, (6., 0., 0.)),)

        def one(key):
            def step(state, _):
                nxt = env.step(state, jp.zeros(17))
                return nxt, (nxt.data.integration_words, nxt.data.pad_audit,
                             nxt.obs["state"], nxt.reward, nxt.info["applied_push"])

            return jax.lax.scan(step, env.reset(key), None, length=68)[1]

        keys = jax.vmap(jax.random.PRNGKey)(jp.arange(170210, 170216))
        replay = jax.jit(jax.vmap(one))
        reference = jax.device_get(replay(keys))
        with partition_native(cylinder.native, 3):
            candidate = jax.device_get(replay(keys))
        for original, faster in zip(reference, candidate):
            np.testing.assert_array_equal(original, faster)
        np.testing.assert_array_equal(candidate[4][:, 60:64, 0], 6.)
        np.testing.assert_array_equal(candidate[4][:, 64:, :], 0.)


if __name__ == "__main__":
    unittest.main()
