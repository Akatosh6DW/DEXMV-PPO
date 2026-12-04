"""Cost accounting must not turn planned or copied budgets into actual work."""

import json
from pathlib import Path
import tempfile
import unittest

from audit_s14_training_cost import inspect_run, inventory


class TrainingCostTests(unittest.TestCase):
    def fixture(self, root, name="run"):
        path = root / name
        path.mkdir()
        (path / "run_config.json").write_text(json.dumps(dict(output=str(path),
            model_sha256="model", seed=1, steps=40960, checkpoint_sha256="parent")))
        (path / "s14_config.json").write_text("{}")
        return path

    def test_partial_and_zero_are_not_full_budgets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.fixture(root)
            (run / "ppo_metrics.jsonl").write_text('{"step": 2560}\n{"step": 5120}\n{"step":')
            (run / "metrics.csv").write_text("step,success30\n0,1\n")
            self.fixture(root, "no_progress")
            result = inventory(root)
            self.assertEqual(result["total_observed_steps"], 5120)
            self.assertEqual(result["by_model_sha256"]["model"]["completed_runs"], 0)

    def test_completed_deduplicates_progress_and_rejects_copied_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.fixture(root)
            (run / "ppo_metrics.jsonl").write_text('{"step": 40960}\n')
            (run / "metrics.csv").write_text("step\n0\n40960\n")
            (run / "summary.json").write_text('{"status":"completed","final_step":40960}')
            self.assertEqual(inspect_run(run)["observed_steps"], 40960)
            copied = root / "initialization"
            copied.mkdir()
            (copied / "run_config.json").write_bytes((run / "run_config.json").read_bytes())
            self.assertEqual(len(inventory(root)["records"]), 1)
            with self.assertRaisesRegex(ValueError, "Copied"):
                inspect_run(copied)


if __name__ == "__main__":
    unittest.main()
