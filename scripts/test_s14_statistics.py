"""Fast tests for the validation statistics, independent of MuJoCo/JAX."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from summarize_s14_validation import CONDITIONS, PRIMARY, load_evaluation, paired_two_way, summarize


class StatisticsTests(unittest.TestCase):
    def test_development_analysis_rejects_misspelled_baseline(self):
        from analyze_s14 import paired_development
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "Missing explicit baseline"):
                paired_development(Path(root), {}, "does_not_exist")

    def test_runtime_rejects_missing_or_different_numerical_settings(self):
        from summarize_s14_validation import validate_runtime
        base = dict(source_sha256={"eval.py": "same"}, jax_version="same", mujoco_version="same",
            numpy_version="same", jax_default_matmul_precision=None, jax_enable_x64=False,
            jax_pmap_shmap_merge=True)
        validate_runtime(base, dict(base))
        for key, changed in (("jax_default_matmul_precision", "highest"),
                             ("jax_enable_x64", True), ("jax_pmap_shmap_merge", False)):
            with self.assertRaises(ValueError):
                validate_runtime(base, dict(base, **{key: changed}))
            missing = dict(base)
            del missing[key]
            with self.assertRaises(ValueError):
                validate_runtime(base, missing)

    def test_development_repeats_keep_common_steps_and_all_runs(self):
        from analyze_s14_repeats import summarize as summarize_repeats
        baseline = {c:{s:self.episode(s, False) for s in (140000, 140001)} for c in CONDITIONS}
        runs = []
        for i in range(3):
            final = {c:{s:self.episode(s, i > 0) for s in (140000, 140001)} for c in CONDITIONS}
            runs.append(dict(name=str(i), training_seed=14001+i, steps={0:baseline, 10:final}))
        rows = summarize_repeats(runs)
        primary = next(r for r in rows if r["step"] == 10 and r["metric"] == PRIMARY)
        self.assertEqual(primary["candidate_counts"], [0, 2, 2])
        self.assertEqual(primary["min_repeat_rate"], 0)
        self.assertAlmostEqual(primary["candidate_mean_rate"], 2/3)
        self.assertEqual(primary["gained_seeds"], [[], [140000, 140001], [140000, 140001]])

    def test_development_repeat_loader_refuses_incomplete_and_duplicate_runs(self):
        from analyze_s14_repeats import read_runs
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory)/str(i) for i in range(3)]
            for i, path in enumerate(paths):
                path.mkdir()
                (path/"run_config.json").write_text(json.dumps(dict(seed=14001+i, output=str(path))))
                (path/"summary.json").write_text(json.dumps(dict(status="completed", final_step=10)))
                for step in (0, 10):
                    checkpoint = path/f"step_{step:09d}"
                    checkpoint.mkdir()
                    (checkpoint/"params.pkl").write_bytes(b"test fixture; not loaded")
                    for condition in CONDITIONS:
                        (checkpoint/f"{condition}_episodes.json").write_text(json.dumps([self.episode(140000)]))
            runs, _ = read_runs(paths)
            self.assertEqual([r["training_seed"] for r in runs], [14001, 14002, 14003])
            with self.assertRaisesRegex(ValueError, "Repeated training seed"):
                read_runs([paths[0]]*3)
            (paths[0]/"summary.json").write_text(json.dumps(dict(status="running", final_step=10)))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                read_runs(paths)

    def test_optimizer_metrics_accept_both_brax_prefixes_without_filling_missing(self):
        from analyze_s14 import optimizer_metric
        for prefix in ("episode/", "training/"):
            self.assertEqual(optimizer_metric({prefix+"kl_mean": .2}, "kl_mean"), .2)
        self.assertIsNone(optimizer_metric({"episode/length": 800}, "kl_mean"))
        self.assertEqual(optimizer_metric({"training/kl_mean": .2, "episode/kl_mean": .2}, "kl_mean"), .2)
        for row in ({"training/kl_mean": .1, "episode/kl_mean": .2}, {"episode/kl_mean": np.nan}):
            with self.assertRaises(ValueError):
                optimizer_metric(row, "kl_mean")

    def test_optimizer_plot_does_not_mix_rolling_and_epoch_averages(self):
        from analyze_s14 import optimizer_series
        rows = [dict(step=10, **{"episode/kl_mean": .1}),
                dict(step=20, **{"episode/kl_mean": .2}),
                dict(step=20, **{"training/kl_mean": .15})]
        series = optimizer_series(rows, "kl_mean")
        self.assertEqual(series["source_prefix"], "episode/")
        self.assertEqual([p["value"] for p in series["points"]], [.1, .2])
        fallback = optimizer_series(rows[-1:], "kl_mean")
        self.assertEqual(fallback["source_prefix"], "training/")
        self.assertEqual(fallback["points"], [dict(step=20, value=.15)])

    def test_model_audit_binds_external_asset_bytes(self):
        from s14_assets import model_assets
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            asset, model = root/"part.stl", root/"model.xml"
            asset.write_bytes(b"one")
            model.write_text('<mujoco><asset><mesh file="part.stl"/></asset></mujoco>')
            before = model_assets(model)
            self.assertEqual(set(before), {str(asset.resolve())})
            asset.write_bytes(b"two")
            self.assertNotEqual(before, model_assets(model))
            model.write_text('<mujoco><include file="part.xml"/></mujoco>')
            with self.assertRaisesRegex(ValueError, "flat XML"):
                model_assets(model)
            model.write_text('<mujoco><compiler meshdir="meshes"/><asset><mesh file="part.stl"/></asset></mujoco>')
            with self.assertRaisesRegex(ValueError, "asset directories"):
                model_assets(model)

    def test_development_sustained_metric_is_not_inferred_from_short_window(self):
        from analyze_s14 import analyze
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, measured in (("old", False), ("new", True)):
                run = root/name
                step = run/"step_000000000"
                step.mkdir(parents=True)
                episode = self.episode(140000)
                if measured:
                    episode["clean_sustained_post_event_success"] = False
                else:
                    del episode["clean_sustained_post_event_success"]
                (step/"push960_episodes.json").write_text(json.dumps([episode]))
                (run/"robustness_summary.json").write_text("{}")
                row = dict(step=0, condition="push960", success30=0, pad_hold_sec=5,
                    post_event_success=1, max_penetration_m=.001, forbidden_rate=0, peak_force_n=8)
                with (run/"robustness_metrics.csv").open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerow(row)
            _, summary = analyze(root)
            metric = "clean_sustained_post_event_success"
            self.assertNotIn(metric, summary["old"]["push960"])
            self.assertEqual(summary["new"]["push960"][metric]["last"], 0)
            self.assertEqual(summary["new"]["push960"]["clean_post_event_success"]["last"], 1)

    def test_selection_refuses_already_used_test_seed(self):
        from freeze_s14_selection import audit_unused
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"push960_episodes.json"
            path.write_text(json.dumps([dict(seed=140015)]))
            self.assertEqual(audit_unused(Path(directory)), 1)
            path.write_text(json.dumps([dict(seed=150000)]))
            with self.assertRaisesRegex(ValueError, "already used"):
                audit_unused(Path(directory))

    def test_recipe_ignores_output_argv_but_not_reward_or_optimizer(self):
        from freeze_s14_selection import training_recipe
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a, b = root/"a", root/"b"
            a.mkdir()
            b.mkdir()
            for path in (a, b):
                (path/"s14_config.json").write_text(json.dumps(dict(argv=[str(path)], condition="push960")))
                (path/"critic_config.json").write_text(json.dumps(dict(critic_lr=.0003)))
            self.assertEqual(training_recipe(a), training_recipe(b))
            (b/"critic_config.json").write_text(json.dumps(dict(critic_lr=.0001)))
            self.assertNotEqual(training_recipe(a), training_recipe(b))

    def test_identity_has_exactly_zero_difference_and_interval(self):
        base = [0, 1, 0, 1]
        result = paired_two_way(base, [base]*3)
        self.assertEqual(result["mean_difference"], 0)
        self.assertEqual(result["paired_two_way_ci95"], [0, 0])

    def test_all_gain_has_unit_interval(self):
        result = paired_two_way([0]*8, [[1]*8]*3)
        self.assertEqual(result["mean_difference"], 1)
        self.assertEqual(result["paired_two_way_ci95"], [1, 1])

    def test_training_variation_not_treated_as_independent_cases(self):
        result = paired_two_way([0]*64, [[0]*64, [1]*64, [1]*64])
        self.assertEqual(result["paired_two_way_ci95"], [0, 1])
        self.assertEqual(result["per_run_difference"], [0, 1, 1])

    def test_shared_cases_are_resampled_together(self):
        base = [0]*64
        one = [0]*32+[1]*32
        a = paired_two_way(base, [one])
        b = paired_two_way(base, [one]*3)
        np.testing.assert_allclose(a["paired_two_way_ci95"], b["paired_two_way_ci95"], atol=.02)
        self.assertGreater(b["paired_two_way_ci95"][1]-b["paired_two_way_ci95"][0], .2)

    def test_invalid_shape_or_nonbinary_rejected(self):
        for base, runs in [([], [[]]), ([1], [[1, 0]]), ([1], [[np.nan]]), ([1], [[.5]])]:
            with self.subTest(base=base, runs=runs), self.assertRaises(ValueError):
                paired_two_way(base, runs)

    @staticmethod
    def episode(seed, success=True):
        return dict(seed=seed, success30=success, success15=success, forbidden=False,
            pre_event_valid=True, post_event_success=success, maintained=success, recovered=False,
            clean_sustained_post_event_success=success, clean_sustained_recovery=False,
            penetration_m=.001, peak_force_n=8., pad_hold_sec=37. if success else 0.,
            broad_hold_sec=37.05 if success else 0.)

    def test_retention_regression_fails_even_with_perfect_push(self):
        baseline = {c:[self.episode(i, c != "push960") for i in range(8)] for c in CONDITIONS}
        candidate = {c:[self.episode(i) for i in range(8)] for c in CONDITIONS}
        self.assertTrue(summarize(baseline, [candidate]*3)["statistical_gates_passed"])
        candidate["friction60"][0]["success30"] = False
        result = summarize(baseline, [candidate]*3)
        self.assertFalse(result["gates"]["retention_drop_at_most_5pp"])
        self.assertFalse(result["statistical_gates_passed"])

    def test_composite_must_pass_both_parent_execution_baselines(self):
        from summarize_s14_validation import include_legacy_comparison
        same_graph = {c:[self.episode(i, c != "push960") for i in range(8)] for c in CONDITIONS}
        legacy = {c:[self.episode(i, c != "push960") for i in range(8)] for c in CONDITIONS}
        candidate = {c:[self.episode(i) for i in range(8)] for c in CONDITIONS}
        same_graph["friction60"][0]["success30"] = False
        candidate["friction60"][0]["success30"] = False
        result = summarize(same_graph, [candidate]*3)
        self.assertTrue(result["statistical_gates_passed"])
        include_legacy_comparison(result, summarize(legacy, [candidate]*3))
        self.assertFalse(result["gates"]["legacy_execution_gates_passed"])
        self.assertFalse(result["statistical_gates_passed"])
        self.assertIn("legacy_single_network_parent", [r["group"] for r in result["counts"]])

    def test_loader_rejects_duplicate_seeds_and_dirty_success(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            config = dict(seeds=[0, 1], horizon=800, conditions=list(CONDITIONS), backend="cpu",
                evaluation_only=True, feedback_ablation=False, phase_guard=None)
            (path/"config.json").write_text(json.dumps(config))
            (path/"summary.json").write_text(json.dumps(dict(status="completed")))
            for c in CONDITIONS:
                (path/f"{c}_episodes.json").write_text(json.dumps([self.episode(0), self.episode(1)]))
            load_evaluation(path, [0, 1])
            target = path/"push960_episodes.json"
            target.write_text(json.dumps([self.episode(0), self.episode(0)]))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_evaluation(path, [0, 1])
            dirty = self.episode(1)
            dirty["penetration_m"] = .004
            target.write_text(json.dumps([self.episode(0), dirty]))
            with self.assertRaisesRegex(ValueError, "contact limits"):
                load_evaluation(path, [0, 1])
            dirty[PRIMARY] = False
            dirty["success30"] = False
            target.write_text(json.dumps([self.episode(0), dirty]))
            load_evaluation(path, [0, 1])


if __name__ == "__main__":
    unittest.main()
