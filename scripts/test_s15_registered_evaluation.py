"""Guard held-out cases without opening the simulation or test trajectories."""

import unittest
from unittest.mock import patch
import evaluate_s15_registered as module


class EvaluationRegistrationTests(unittest.TestCase):
    def test_fixed_checkpoints(self):
        self.assertEqual(module.checkpoint_steps("base"), [0,10240,20480,40960,81920,163840])
        self.assertEqual(module.checkpoint_steps("adapt"), [0,20480,40960,61440])
        with self.assertRaises(ValueError):
            module.checkpoint_steps("collect")

    def test_no_cherry_picked_test_subset(self):
        self.assertEqual(module.test_seeds(162000,64), list(range(162000,162064)))
        for start, count in ((161000,64), (162000,4), (162001,63), (162000,0)):
            with self.assertRaises(ValueError):
                module.test_seeds(start,count)

    def test_incomplete_training_blocks_freeze(self):
        with patch.object(module, "load_frozen", return_value={"jobs":{"missing":{}}}), \
                patch.object(module, "validate_completed", side_effect=ValueError("not completed")), \
                patch.object(module.Path, "open") as opened:
            with self.assertRaisesRegex(ValueError, "not completed"):
                module.freeze_evaluation()
            opened.assert_not_called()


if __name__ == "__main__":
    unittest.main()
