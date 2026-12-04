from pathlib import Path
import unittest

import jax
import numpy as np
from probe_s15_reference_shape import check_reference_pair, make_env


class ShapeTests(unittest.TestCase):
    def test_same_endpoint_model_and_initial_state(self):
        inp=Path(__file__).resolve().parents[1]/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        envs=[make_env("S07",inp/"model.xml","residual",inp/"reference.npz",variant=v)
              for v in ("video","linear")]
        check_reference_pair(*envs)
        states=[e.reset(jax.random.PRNGKey(164016)) for e in envs]
        np.testing.assert_array_equal(states[0].data.qpos,states[1].data.qpos)
        for field in ("geom_friction","geom_size","geom_contype","geom_conaffinity","body_mass","body_inertia"):
            np.testing.assert_array_equal(getattr(envs[0].mj_model,field),getattr(envs[1].mj_model,field))
        with self.assertRaises(ValueError):
            check_reference_pair(envs[0],envs[0])


if __name__ == "__main__":
    unittest.main()
