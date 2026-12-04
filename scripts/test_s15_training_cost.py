import json
from pathlib import Path
import tempfile
import unittest

from audit_s15_training_cost import inspect_run, inventory


class CostTests(unittest.TestCase):
    def fixture(self, root, name, stage="base"):
        run = root/name
        run.mkdir()
        (run/"run_config.json").write_text(json.dumps(dict(output=str(run), method="guided",
            seed=1, steps=20480, bc_updates=4000, dataset_sha256="one_dataset")))
        (run/"s15_config.json").write_text(json.dumps(dict(stage=stage, parent_checkpoint=None)))
        return run

    def test_partial_is_lower_bound_and_bc_is_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = self.fixture(root, "partial")
            (run/"ppo_metrics.jsonl").write_text('{"step":2560}\n{"step":5120}\n{"step":')
            (run/"bc_loss.json").write_text('[{"step":1},{"step":4000}]')
            (root/"initialization").mkdir()
            (root/"initialization/run_config.json").write_bytes((run/"run_config.json").read_bytes())
            result = inventory(root)
            self.assertEqual(len(result["records"]), 1)
            self.assertEqual(result["total_observed_online_steps"], 5120)
            self.assertEqual(result["total_observed_bc_updates"], 4000)
            self.assertEqual(result["records"][0]["status"], "incomplete_or_live_lower_bound")

    def test_parent_is_not_recounted_and_dataset_is_deduplicated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = self.fixture(root, "base")
            b = self.fixture(root, "adapt", "adapt")
            for run in (a,b):
                (run/"summary.json").write_text('{"status":"completed","final_step":20480}')
            (b/"s15_config.json").write_text(json.dumps(dict(stage="adapt", parent_checkpoint=str(a/"params.pkl"))))
            result = inventory(root)
            self.assertEqual(result["total_observed_online_steps"], 40960)
            self.assertEqual(result["unique_dataset_sha256"], ["one_dataset"])
            copied = self.fixture(root, "copy")
            (copied/"run_config.json").write_bytes((a/"run_config.json").read_bytes())
            with self.assertRaisesRegex(ValueError, "Copied"):
                inspect_run(copied)

    def test_collection_not_counted_as_ppo(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.fixture(Path(tmp), "collect", "collect")
            (run/"summary.json").write_text('{"status":"completed","final_step":0}')
            folder = run/"step_000000000"
            folder.mkdir()
            (folder/"episodes.json").write_text('[{"seed":163000},{"seed":163001}]')
            row = inspect_run(run)
            self.assertEqual(row["observed_online_steps"], 0)
            self.assertEqual(row["recorded_callback_control_slots"], 1600)

    def test_registered_nested_runs_are_counted_once_and_separately(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev = self.fixture(root, "development")
            registered = root/"F01_registered"
            registered.mkdir()
            formal = self.fixture(registered, "base_guided_s16011")
            for run in (dev,formal):
                (run/"summary.json").write_text('{"status":"completed","final_step":20480}')
            result = inventory(root)
            self.assertEqual(result["total_observed_online_steps"], 40960)
            self.assertEqual(result["by_cohort"]["registered"]["observed_online_steps"],20480)
            self.assertEqual(result["by_cohort"]["development"]["runs"],1)


if __name__ == "__main__":
    unittest.main()
