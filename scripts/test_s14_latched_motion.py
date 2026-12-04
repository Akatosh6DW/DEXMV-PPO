"""Physical gate memory, reset, and zero-correction equivalence checks."""

import unittest
import jax
import jax.numpy as jp
import numpy as np

from run_s14_latched_motion import LatchedMotionResidual
from run_s14_motion_residual import MotionResidual
from run_s14_job import make_env, runner
from run_s14_phase_guard import load_base


class LatchedMotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inp = runner.ROOT/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        cls.base = load_base(cls.inp/"initialization/params.pkl", cls.inp)

    def fresh(self, kind=LatchedMotionResidual):
        return kind(make_env("S07", self.inp/"model.xml", "residual",
            self.inp/"reference.npz", condition="push960"), self.base)

    def test_latch_persists_but_reset_clears(self):
        env = self.fresh()
        state = env.reset(jax.random.PRNGKey(142200))
        step = jax.jit(env.step)
        for _ in range(61):
            state = step(state, jp.zeros(17))
        self.assertEqual(float(state.info["motion_latch"]), 0.)
        # Synthetic sensor input tests only the controller, not physical success.
        state = state.replace(obs=dict(state.obs, state=state.obs["state"].at[71:74].set(jp.array([.12, 0., 0.]))))
        state = step(state, jp.ones(17))
        self.assertAlmostEqual(float(state.info["motion_latch"]), .5, places=6)
        state = state.replace(obs=dict(state.obs, state=state.obs["state"].at[71:74].set(0.)))
        state = step(state, jp.ones(17))
        self.assertAlmostEqual(float(state.metrics["motion_gate"]), .5, places=6)
        self.assertLessEqual(float(jp.max(jp.abs(state.info["requested_residual"]))), .080001)
        self.assertEqual(float(env.reset(jax.random.PRNGKey(142201)).info["motion_latch"]), 0.)

    def test_zero_correction_matches_instantaneous_through_push(self):
        envs = (self.fresh(MotionResidual), self.fresh())
        states = [e.reset(jax.random.PRNGKey(142200)) for e in envs]
        steps = [jax.jit(e.step) for e in envs]
        for _ in range(220):
            states = [f(s, jp.zeros(17)) for f, s in zip(steps, states)]
            for field in ("integration_words",):
                np.testing.assert_array_equal(getattr(states[0].data, field), getattr(states[1].data, field))
            np.testing.assert_array_equal(states[0].obs["state"], states[1].obs["state"])
            np.testing.assert_array_equal(states[0].reward, states[1].reward)
            np.testing.assert_array_equal(states[0].info["requested_residual"], states[1].info["requested_residual"])
        self.assertGreater(float(states[1].info["motion_latch"]), 0.)

    def test_training_auto_reset_clears_each_domain_latch(self):
        from run_s14_mixture import balanced_wrap
        domains = [self.fresh() for _ in range(4)]
        env = balanced_wrap(domains[0], domains=domains, episode_length=1)
        state = env.reset(jax.random.split(jax.random.PRNGKey(142200), 4))
        state = state.replace(info=dict(state.info, motion_latch=jp.ones(4)))
        nxt = jax.jit(env.step)(state, jp.zeros((4, 17)))
        np.testing.assert_array_equal(nxt.done, np.ones(4))
        np.testing.assert_array_equal(nxt.info["motion_latch"], np.zeros(4))

    def test_feedback_freeze_captures_total_not_new_proposal(self):
        from evaluate_s14 import FrozenResidual
        plain = make_env("S07", self.inp/"model.xml", "residual", self.inp/"reference.npz")
        env = LatchedMotionResidual(FrozenResidual(plain, 3.), self.base)
        state = env.reset(jax.random.PRNGKey(142200))
        step = jax.jit(env.step)
        for _ in range(61):
            state = step(state, jp.zeros(17))
        frozen = np.asarray(state.info["requested_residual"]).copy()
        state = state.replace(info=dict(state.info, motion_latch=jp.float32(1)))
        state = step(state, jp.ones(17))
        self.assertEqual(float(state.metrics["motion_gate"]), 1.)
        np.testing.assert_array_equal(state.info["requested_residual"], frozen)

    def test_post_push_freeze_preserves_prefix_and_active_latch(self):
        from evaluate_s14 import FrozenResidual
        def physical():
            return make_env("S07", self.inp/"model.xml", "residual",
                self.inp/"reference.npz", condition="push960")
        full = LatchedMotionResidual(physical(), self.base)
        frozen = LatchedMotionResidual(FrozenResidual(physical(), 10.3), self.base)
        states = [e.reset(jax.random.PRNGKey(142200)) for e in (full, frozen)]
        steps = [jax.jit(e.step) for e in (full, frozen)]
        for _ in range(207):
            states = [f(s, jp.zeros(17)) for f, s in zip(steps, states)]
            np.testing.assert_array_equal(states[0].data.integration_words, states[1].data.integration_words)
        self.assertGreater(float(states[1].info["motion_latch"]), 0.)
        captured = np.asarray(states[1].info["requested_residual"]).copy()
        nxt = steps[1](states[1], jp.ones(17))
        np.testing.assert_array_equal(nxt.info["requested_residual"], captured)

    def test_metadata_binds_memory_and_both_sources(self):
        import hashlib
        import json
        from pathlib import Path
        import tempfile
        from s14_checkpoint_interface import motion_metadata
        metadata = dict(
            architecture="frozen video-residual actor plus latched motion-gated PPO correction",
            action="q_ref + .08*clip(base_actor(obs)+latch*new_actor(obs), -1, 1)",
            gate="latch=max(previous_latch, motion_gate(obs)); reset latch=0 each physical episode",
            gate_memory="episode_running_max", gate_in_actor_observation=False,
            gate_velocity_actor_indices=[71,72,73], velocity_observation_scale=2.,
            future_event_label_used=False, condition_label_used=False, base_network_frozen=True,
            total_residual_bound_rad=.08, correction_limit_rad=.08,
            training_and_evaluation_same_composition=True,
            source_sha256=hashlib.sha256(b"latched").hexdigest(),
            instantaneous_source_sha256=hashlib.sha256(b"instant").hexdigest())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/"sources").mkdir()
            (root/"sources/run_s14_latched_motion.py").write_bytes(b"latched")
            dependency = root/"sources/run_s14_motion_residual.py"
            dependency.write_bytes(b"instant")
            side = root/"motion_residual_config.json"
            side.write_text(json.dumps(metadata))
            self.assertEqual(motion_metadata(root, dict(motion_residual=metadata)), metadata)
            dependency.write_bytes(b"other")
            with self.assertRaises(ValueError):
                motion_metadata(root, dict(motion_residual=metadata))
            dependency.write_bytes(b"instant")
            metadata["gate_memory"] = "unregistered"
            side.write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                motion_metadata(root, dict(motion_residual=metadata))


if __name__ == "__main__":
    unittest.main()
