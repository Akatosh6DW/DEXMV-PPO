import unittest
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np
from run_s15_phase_correction import PhaseCorrection, phase_latch
from s15_controllers import INITIALIZE, DisturbanceCorrection, make_env, runner
from s13_runtime import digest


class PhaseTests(unittest.TestCase):
    def test_evaluation_preserves_gate_and_rejects_changed_source(self):
        from evaluate_s15 import correction_class
        self.assertIs(correction_class({}), DisturbanceCorrection)
        config = dict(correction_gate_variant=dict(name="phase_open", onset_sec=3.,
            source_sha256=digest(Path(__file__).with_name("run_s15_phase_correction.py"))))
        self.assertIs(correction_class(config), PhaseCorrection)
        config["correction_gate_variant"]["source_sha256"] = "changed"
        with self.assertRaises(ValueError):
            correction_class(config)

    def test_boundary_and_latch(self):
        np.testing.assert_array_equal(phase_latch(jp.zeros(4), jp.array([0, 59, 60, 200]), .05),
                                      [0, 0, 1, 1])
        self.assertEqual(float(phase_latch(jp.float32(.4), jp.int32(59), .05)),
                         float(jp.float32(.4)))

    def test_zero_proposal_preserves_physics_across_release(self):
        inp = runner.ROOT/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        def env():
            return make_env("S07", inp/"model.xml", "residual", inp/"reference.npz")
        _, parent = INITIALIZE(env(), 16001, .1)
        wrapped = [DisturbanceCorrection(env(), parent), PhaseCorrection(env(), parent)]
        states = [e.reset(jax.random.PRNGKey(161000)) for e in wrapped]
        steps = [jax.jit(e.step) for e in wrapped]
        for _ in range(65):
            states = [f(s, jp.zeros(17)) for f, s in zip(steps, states)]
            np.testing.assert_array_equal(states[0].data.integration_words, states[1].data.integration_words)
        self.assertEqual(float(states[1].info["motion_latch"]), 1.)
        np.testing.assert_array_equal(states[1].info["correction_requested"], np.zeros(17))
        reset = wrapped[1].reset(jax.random.PRNGKey(161000))
        self.assertEqual(float(reset.info["motion_latch"]), 0.)


if __name__ == "__main__":
    unittest.main()
