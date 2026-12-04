"""Test the explicit frozen-base controller and its observable-only motion gate."""

import unittest
import jax
import jax.numpy as jp
import numpy as np

from run_s14_motion_residual import MotionResidual, motion_gate, zero_mean_copy
from run_s14_job import make_env, runner
from run_s14_phase_guard import load_base


class MotionResidualTests(unittest.TestCase):
    def test_metadata_and_base_loader_refuse_flattened_controller(self):
        import hashlib
        import json
        from pathlib import Path
        import tempfile
        from s14_checkpoint_interface import motion_metadata
        metadata = dict(
            architecture="frozen video-residual actor plus motion-gated PPO correction",
            action="q_ref + .08*clip(base_actor(obs)+gate(obs)*new_actor(obs), -1, 1)",
            gate="zero before 3s; clip((object_speed_m_s-.02)/.08,0,1) afterwards",
            gate_velocity_actor_indices=[71,72,73], velocity_observation_scale=2.,
            future_event_label_used=False, condition_label_used=False, base_network_frozen=True,
            total_residual_bound_rad=.08, correction_limit_rad=.08,
            training_and_evaluation_same_composition=True,
            source_sha256=hashlib.sha256(b"snapshot").hexdigest())
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path/"sources").mkdir()
            source = path/"sources/run_s14_motion_residual.py"
            source.write_bytes(b"snapshot")
            config = dict(motion_residual=metadata)
            (path/"run_config.json").write_text(json.dumps(config))
            side = path/"motion_residual_config.json"
            side.write_text(json.dumps(metadata))
            self.assertEqual(motion_metadata(path, config), metadata)
            with self.assertRaises(ValueError):
                motion_metadata(path, {})
            source.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                motion_metadata(path, config)
            side.unlink()
            with self.assertRaises(ValueError):
                load_base(path/"params.pkl", path)

    def test_feedback_freeze_is_inside_composition(self):
        from evaluate_s14 import FrozenResidual
        inp = runner.ROOT/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        base = load_base(inp/"initialization/params.pkl", inp)
        plain = make_env("S07", inp/"model.xml", "residual", inp/"reference.npz")
        env = MotionResidual(FrozenResidual(plain, 3.), base)
        state = env.reset(jax.random.PRNGKey(142200))
        step = jax.jit(env.step)
        for _ in range(61):
            state = step(state, jp.zeros(17))
        frozen = np.asarray(state.info["requested_residual"]).copy()
        # Perturb the observable velocity to exercise an active gate. This is
        # a control-path test, not a physical recovery-performance experiment.
        state = state.replace(obs=dict(state.obs, state=state.obs["state"].at[71].set(.2)))
        nxt = step(state, jp.ones(17))
        self.assertAlmostEqual(float(nxt.metrics["motion_gate"]), 1., places=6)
        np.testing.assert_array_equal(nxt.info["requested_residual"], frozen)
        self.assertLessEqual(float(np.max(np.abs(frozen))), .08)

    def test_gate_uses_velocity_and_release_clock_only(self):
        obs = jp.zeros(123)
        self.assertEqual(float(motion_gate(obs, 200, .05)), 0.)
        moving = obs.at[71].set(.2)
        self.assertEqual(float(motion_gate(moving, 59, .05)), 0.)
        self.assertAlmostEqual(float(motion_gate(moving, 60, .05)), 1., places=6)
        self.assertAlmostEqual(float(motion_gate(obs.at[71].set(.12), 80, .05)), .5, places=6)
        # No event clock, reference phase, contact success label or domain ID.
        changed = moving.at[112].set(.95)
        self.assertEqual(float(motion_gate(moving, 80, .05)), float(motion_gate(changed, 80, .05)))

    def test_zero_correction_reproduces_frozen_base_through_push(self):
        inp = runner.ROOT/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        base = load_base(inp/"initialization/params.pkl", inp)
        def fresh():
            return make_env("S07", inp/"model.xml", "residual", inp/"reference.npz", condition="push960")
        plain, composed = fresh(), MotionResidual(fresh(), base)
        net, _ = runner.initialize_matched(plain, 0, .1)
        policy = runner.networks.make_inference_fn(net)(base, deterministic=True)
        correction = zero_mean_copy(base)
        new_policy = runner.networks.make_inference_fn(net)(correction, deterministic=True)
        a, b = [env.reset(jax.random.PRNGKey(142200)) for env in (plain, composed)]
        # Both controllers include actor inference inside the same JIT boundary.
        # Eager actor inference versus fused inference can differ by roundoff.
        moves = [jax.jit(lambda state, action: plain.step(state,
                    policy(state.obs, jax.random.PRNGKey(0))[0])), jax.jit(composed.step)]
        for _ in range(220):
            action = policy(a.obs, jax.random.PRNGKey(0))[0]
            proposal = new_policy(b.obs, jax.random.PRNGKey(0))[0]
            np.testing.assert_array_equal(proposal, np.zeros(17))
            a, b = moves[0](a, action), moves[1](b, proposal)
            np.testing.assert_array_equal(a.data.integration_words, b.data.integration_words)
            np.testing.assert_array_equal(a.obs["state"], b.obs["state"])
            np.testing.assert_array_equal(a.info["requested_residual"], b.info["requested_residual"])
            np.testing.assert_array_equal(a.reward, b.reward)
        for old, new in zip(jax.tree_util.tree_leaves(base[2]), jax.tree_util.tree_leaves(correction[2])):
            np.testing.assert_array_equal(old, new)
        self.assertGreater(float(np.linalg.norm(base[1]["params"]["hidden_2"]["kernel"][:, :17])), 0.)


if __name__ == "__main__":
    unittest.main()
