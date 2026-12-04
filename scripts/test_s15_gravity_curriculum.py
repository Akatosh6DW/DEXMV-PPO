import unittest
import jax
import mujoco
import numpy as np
from run_s15_gravity_curriculum import assist_object
from s15_controllers import make_env, runner


class GravityTests(unittest.TestCase):
    def test_only_training_object_gravity_changes_and_native_free_fall(self):
        inp = runner.ROOT/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        def make():
            return make_env("S07", inp/"model.xml", "pure", inp/"reference.npz")
        normal, assisted = make(), make()
        original_gravity = normal.mj_model.opt.gravity.copy()
        assist_object(assisted, 0.)
        np.testing.assert_array_equal(normal.mj_model.body_gravcomp, 0.)
        np.testing.assert_array_equal(assisted.mj_model.opt.gravity, original_gravity)
        self.assertEqual(np.count_nonzero(assisted.mj_model.body_gravcomp), 1)
        heights = []
        for env in (normal, assisted):
            state = env.reset(jax.random.PRNGKey(164004))
            data = env.native.restore(np.asarray(state.data.integration_words))
            qid = int(env._cube_qids[0])
            data.qpos[qid] += 1.  # No possible hand/table contact in this free-fall check.
            data.qpos[qid+2] = 1.
            data.mocap_pos[:,2] = -1.
            mujoco.mj_forward(env.mj_model, data)
            packed = env.native.pack(data)
            nxt = env.native.single("forced_step", packed.integration_words, packed.ctrl,
                                    packed.mocap_pos, np.zeros(3))
            heights.append(float(nxt.qpos[qid+2]))
        self.assertLess(heights[0], .99)
        self.assertAlmostEqual(heights[1], 1., places=6)


if __name__ == "__main__":
    unittest.main()
