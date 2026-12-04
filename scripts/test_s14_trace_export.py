"""Fail-closed checks for additional trajectory exports."""

import unittest
import numpy as np

from export_s14_push_trace import verify_replay


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.episodes = [dict(seed=140000+i, success30=i == 0) for i in range(3)]
        self.trace = dict(qpos=np.zeros((3, 800, 2)), active=np.ones((3, 800), bool))
        self.preview = {k:v[:2].copy() for k,v in self.trace.items()}

    def test_exact_replay(self):
        verify_replay(self.episodes, self.episodes, self.trace, self.preview)

    def test_missing_or_changed_episode(self):
        with self.assertRaises(ValueError):
            verify_replay(self.episodes, self.episodes[::-1], self.trace, self.preview)

    def test_trajectory_difference(self):
        self.trace["qpos"][0, 200, 0] = 1e-8
        with self.assertRaises(AssertionError):
            verify_replay(self.episodes, self.episodes, self.trace, self.preview)

    def test_nonfinite_unsaved_case(self):
        self.trace["qpos"][2, 100, 0] = np.nan
        with self.assertRaises(ValueError):
            verify_replay(self.episodes, self.episodes, self.trace, self.preview)

    def test_incomplete_horizon(self):
        self.trace = {k:v[:, :799] for k,v in self.trace.items()}
        with self.assertRaises(ValueError):
            verify_replay(self.episodes, self.episodes, self.trace, self.preview)


if __name__ == "__main__":
    unittest.main()
