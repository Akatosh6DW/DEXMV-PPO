"""Reject backend and composite mismatches in feedback-effect reports."""

from copy import deepcopy
import unittest

from analyze_s14_feedback import validate_pairing


def fixture(motion=False):
    base = dict(model_sha256="model", reference_sha256="ref", model_assets_sha256={"mesh":"sha"},
        seeds=[141800, 141801], horizon=800, conditions=["push960"], backend="cpu",
        motion_residual={"base_checkpoint_sha256":"base", "gate_memory":"episode_running_max"} if motion else None,
        source_sha256={"evaluate_s14.py":"source"}, jax_version="jax", mujoco_version="mj",
        numpy_version="np", jax_default_matmul_precision="highest", jax_enable_x64=False,
        jax_pmap_shmap_merge=False, phase_guard=None, feedback_ablation=False,
        checkpoint_sha256="initial", method="motion_residual" if motion else "residual")
    configs = [deepcopy(base) for _ in range(3)]
    configs[1]["checkpoint_sha256"] = configs[2]["checkpoint_sha256"] = "learned"
    configs[2].update(feedback_ablation=True,
        method="frozen_feedback_motion_residual" if motion else "frozen_feedback_residual")
    return configs


class FeedbackPairingTests(unittest.TestCase):
    def test_registered_single_and_composite(self):
        for motion in (False, True):
            validate_pairing(fixture(motion))

    def test_runtime_model_and_source_mismatches(self):
        for key, value in (("backend", "gpu"), ("jax_default_matmul_precision", None),
                ("jax_pmap_shmap_merge", True), ("source_sha256", {}),
                ("model_assets_sha256", {}), ("model_sha256", "different")):
            with self.subTest(key=key):
                configs = fixture(True)
                configs[2][key] = value
                with self.assertRaises(ValueError):
                    validate_pairing(configs)

    def test_same_weights_are_not_enough_without_same_composition(self):
        configs = fixture(True)
        configs[2]["motion_residual"]["base_checkpoint_sha256"] = "other-parent"
        with self.assertRaisesRegex(ValueError, "motion_residual"):
            validate_pairing(configs)

    def test_roles_weights_and_freeze_flag(self):
        for key, value in (("method", "motion_residual"), ("checkpoint_sha256", "other"),
                ("feedback_ablation", False), ("phase_guard", {"switch_sec":3})):
            with self.subTest(key=key):
                configs = fixture(True)
                configs[2][key] = value
                with self.assertRaises(ValueError):
                    validate_pairing(configs)

    def test_explicit_condition_selection_does_not_relax_runtime_pairing(self):
        configs = fixture(True)
        configs[0]["conditions"] = configs[1]["conditions"] = ["nominal", "friction60", "push960", "mass200"]
        with self.assertRaisesRegex(ValueError, "conditions"):
            validate_pairing(configs)
        validate_pairing(configs, "push960")
        configs[2]["backend"] = "gpu"
        with self.assertRaisesRegex(ValueError, "backend"):
            validate_pairing(configs, "push960")

    def test_missing_duplicate_or_unregistered_selected_condition(self):
        for conditions in (["nominal"], ["push960", "push960"]):
            configs = fixture(True)
            configs[2]["conditions"] = conditions
            with self.assertRaises(ValueError):
                validate_pairing(configs, "push960")
        with self.assertRaises(ValueError):
            validate_pairing(fixture(), "nominal")


if __name__ == "__main__":
    unittest.main()
