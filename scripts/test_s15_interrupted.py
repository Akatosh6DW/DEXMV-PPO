import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import archive_s15_interrupted as runner
from audit_s15_training_cost import inventory


class InterruptedTests(unittest.TestCase):
    def fixture(self, tmp):
        root = Path(tmp)
        out = root/"F01_registered"
        path = out/"base_residual_s16011"
        path.mkdir(parents=True)
        (out/"protocol.json").write_text("{}")
        (path/"run_config.json").write_text(json.dumps(dict(output=str(path),method="residual",
            steps=163840,seed=16011,bc_updates=0)))
        (path/"s15_config.json").write_text('{"stage":"base"}')
        (path/"ppo_metrics.jsonl").write_text('{"step":92160}\n')
        (path/"params.pkl").write_bytes(b"unchanged checkpoint fixture")
        manifest = dict(jobs={path.name:dict(steps=[0,163840])})
        return root,out,path,manifest

    def test_archive_retains_hashes_and_counts_interrupted_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,out,path,manifest = self.fixture(tmp)
            expected = hashlib.sha256((path/"params.pkl").read_bytes()).hexdigest()
            with patch.object(runner,"OUT",out), patch.object(runner,"load_frozen",return_value=manifest):
                record = runner.archive(path.name,143,"Session exited; cause unknown")
            archived = Path(record["archive_output"])
            self.assertFalse(path.exists())
            self.assertEqual(hashlib.sha256((archived/"params.pkl").read_bytes()).hexdigest(),expected)
            result = inventory(root)
            self.assertEqual(result["by_cohort"]["registered_interrupted"]["observed_online_steps"],92160)
            self.assertEqual(result["records"][0]["status"],"interrupted_lower_bound")
            (archived/"s15_config.json").write_text('{"stage":"adapt"}')
            with self.assertRaisesRegex(ValueError,"configuration changed"):
                inventory(root)

    def test_completed_attempt_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,out,path,manifest = self.fixture(tmp)
            (path/"summary.json").write_text('{"status":"completed"}')
            with patch.object(runner,"OUT",out), patch.object(runner,"load_frozen",return_value=manifest):
                with self.assertRaisesRegex(ValueError,"completed"):
                    runner.archive(path.name,143,"Unknown signal")
            self.assertTrue(path.exists())

    def test_unknown_exit_code_and_separate_initializer_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,out,path,manifest = self.fixture(tmp)
            initializer = path.with_name(path.name+"_initialization")
            initializer.mkdir()
            (initializer/"params.pkl").write_bytes(b"original initializer")
            with patch.object(runner,"OUT",out), patch.object(runner,"load_frozen",return_value=manifest):
                record = runner.archive(path.name,None,"Stopped, with no recorded exit status")
            self.assertIsNone(record["exit_code"])
            self.assertFalse(initializer.exists())
            saved = Path(record["archive_output"])/"original_initialization/params.pkl"
            self.assertEqual(saved.read_bytes(),b"original initializer")
            self.assertEqual(inventory(root)["total_observed_online_steps"],92160)


if __name__ == "__main__":
    unittest.main()
