"""Reject flattened or mismatched composite origins before held-out selection."""

import copy
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from s14_composite_provenance import assert_same_tree, sha, validate_origin, zero_mean_parent
from summarize_s14_validation import validate_controller_roles


class CompositeProvenanceTests(unittest.TestCase):
    def test_recipe_requires_explicit_registered_controller(self):
        from freeze_s14_selection import training_recipe
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root/"motion_residual_config.json"
            path.write_text(json.dumps(dict(gate_memory="episode_running_max")))
            with self.assertRaises(ValueError):
                training_recipe(root)
            self.assertIn("motion_residual_config.json", training_recipe(root, "latched_motion_v1"))
            path.write_text(json.dumps(dict(gate_memory="other")))
            with self.assertRaises(ValueError):
                training_recipe(root, "latched_motion_v1")

    def test_roles_bind_base_new_branch_and_zero_baseline(self):
        meta = dict(base_checkpoint_sha256="parent", gate_memory="episode_running_max")
        origin = dict(metadata=meta, zero_correction_checkpoint_sha256="zero")
        selection = dict(controller="latched_motion_v1", parent_checkpoint_sha256="parent",
            baseline_evaluation=dict(method="motion_residual", checkpoint_sha256="zero", motion_residual=meta),
            candidates=[dict(checkpoint_sha256="new", composite_origin=origin)])
        configs = [selection["baseline_evaluation"],
            dict(method="motion_residual", checkpoint_sha256="new", motion_residual=meta),
            dict(method="zero_residual_reference", checkpoint_sha256=None, motion_residual=None)]
        validate_controller_roles(selection, configs)
        for key, value in (("method", "residual"), ("motion_residual", None), ("checkpoint_sha256", "other")):
            broken = copy.deepcopy(configs)
            broken[1][key] = value
            with self.assertRaises(ValueError):
                validate_controller_roles(selection, broken)
        bad = copy.deepcopy(selection)
        bad["baseline_evaluation"]["checkpoint_sha256"] = "parent"
        with self.assertRaises(ValueError):
            validate_controller_roles(bad, configs)
        bad = copy.deepcopy(selection)
        bad["parent_checkpoint_sha256"] = "other"
        with self.assertRaises(ValueError):
            validate_controller_roles(bad, configs)

    def test_legacy_roles_still_require_original_parent(self):
        selection = dict(parent_checkpoint_sha256="parent", candidates=[dict(checkpoint_sha256="new")])
        configs = [dict(method="residual", checkpoint_sha256="parent"),
                   dict(method="residual", checkpoint_sha256="new"),
                   dict(method="zero_residual_reference", checkpoint_sha256=None)]
        validate_controller_roles(selection, configs)
        selection["baseline_evaluation"] = dict(method="residual", checkpoint_sha256="other", motion_residual=None)
        with self.assertRaises(ValueError):
            validate_controller_roles(selection, configs)

    def test_origin_requires_exact_zero_copy_and_bound_sources(self):
        from run_s14_job import runner
        _, parent = runner.initialize_matched(SimpleNamespace(arm="residual"), 41, .1)
        head = parent[1]["params"]["hidden_2"]
        head["kernel"] = np.array(head["kernel"], copy=True)
        head["kernel"][0, 0] = .2
        initial = zero_mean_parent(parent)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = root/"base"
            base.mkdir()
            parent_path = base/"params.pkl"
            parent_path.write_bytes(pickle.dumps(parent))
            parent_config = dict(method="residual", actor_dim=123, critic_dim=140,
                model_sha256="model", reference_sha256="reference")
            (base/"run_config.json").write_text(json.dumps(parent_config))
            run = root/"run"
            (run/"sources").mkdir(parents=True)
            (run/"step_000000000").mkdir()
            step0 = run/"step_000000000/params.pkl"
            step0.write_bytes(pickle.dumps(initial))
            initializer = root/"initial.pkl"
            initializer.write_bytes(pickle.dumps(initial))
            source = run/"sources/run_s14_latched_motion.py"
            source.write_bytes(b"latched")
            dependency = run/"sources/run_s14_motion_residual.py"
            dependency.write_bytes(b"instant")
            metadata = dict(
                architecture="frozen video-residual actor plus latched motion-gated PPO correction",
                action="q_ref + .08*clip(base_actor(obs)+latch*new_actor(obs), -1, 1)",
                gate="latch=max(previous_latch, motion_gate(obs)); reset latch=0 each physical episode",
                gate_memory="episode_running_max", gate_in_actor_observation=False,
                gate_velocity_actor_indices=[71,72,73], velocity_observation_scale=2.,
                future_event_label_used=False, condition_label_used=False, base_network_frozen=True,
                total_residual_bound_rad=.08, correction_limit_rad=.08,
                training_and_evaluation_same_composition=True,
                base_checkpoint=str(parent_path), base_checkpoint_sha256=sha(parent_path),
                source_sha256=sha(source), instantaneous_source_sha256=sha(dependency))
            (run/"motion_residual_config.json").write_text(json.dumps(metadata))
            config = dict(parent_config, motion_residual=metadata, checkpoint=str(initializer),
                checkpoint_sha256=sha(initializer), source_sha256={source.name:sha(source), dependency.name:sha(dependency)})
            training = dict(checkpoint_sha256=sha(initializer))
            record = validate_origin(run, config, training, parent_path, parent_config)
            self.assertEqual(record["kind"], "latched_motion_v1")
            # Nonzero step-zero action is not a frozen-parent baseline.
            broken = copy.deepcopy(initial)
            broken[1]["params"]["hidden_2"]["bias"][0] = .001
            step0.write_bytes(pickle.dumps(broken))
            with self.assertRaises(ValueError):
                validate_origin(run, config, training, parent_path, parent_config)
            step0.write_bytes(pickle.dumps(initial))
            source.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                validate_origin(run, config, training, parent_path, parent_config)
            assert_same_tree(initial, zero_mean_parent(parent))
            self.assertTrue(np.any(np.asarray(parent[1]["params"]["hidden_2"]["kernel"][:, :17]) != 0))


if __name__ == "__main__":
    unittest.main()
