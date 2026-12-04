import unittest
from unittest.mock import patch
import sys
import numpy as np
import run_s15_bc_transition as balanced
from run_s15_bc_transition import transition_arrays


class SamplingTests(unittest.TestCase):
    def test_composed_entry_restores_hooks_after_failure(self):
        dataset, train = balanced.job.runner.dataset_arrays, balanced.job.runner.train.train
        def entry():
            self.assertIsNot(balanced.job.runner.dataset_arrays, dataset)
            self.assertIsNot(balanced.job.runner.train.train, train)
            raise RuntimeError("controlled test")
        argv = ["test", "--stage", "base", "--method", "guided", "--output", "/tmp/unused"]
        with patch.object(sys, "argv", argv), self.assertRaisesRegex(RuntimeError, "controlled test"):
            balanced.main(entry=entry)
        self.assertIs(balanced.job.runner.dataset_arrays, dataset)
        self.assertIs(balanced.job.runner.train.train, train)

    def test_phase_balance_preserves_validation_and_original_targets(self):
        obs = np.arange(4*800*3).reshape(4, 800, 3).astype(float)
        action = obs+10
        arrays, meta = transition_arrays(obs, action, np.ones((4,800), bool))
        early, target, late, late_target, valid, valid_target = map(np.asarray, arrays)
        np.testing.assert_array_equal(early, obs[:3,:30].reshape(-1,3))
        np.testing.assert_array_equal(valid, obs[3])
        np.testing.assert_array_equal(valid_target, action[3])
        np.testing.assert_array_equal(late_target, late+10)
        self.assertEqual(meta["transition_repetitions"], 25)
        self.assertAlmostEqual(sum(meta["batch_phase_probabilities"]), 1.)
        self.assertLess(abs(meta["batch_phase_probabilities"][1]-.25), .01)
        self.assertTrue((late[:,0] < obs[3,0,0]).all())

    def test_missing_transition_rejected(self):
        active = np.ones((4,800), bool)
        active[:,30:60] = False
        with self.assertRaises(ValueError):
            transition_arrays(np.zeros((4,800,3)), np.zeros((4,800,3)), active)


if __name__ == "__main__":
    unittest.main()
