"""A searched short window is neither dirty-contact success nor a 40s claim."""

import unittest
import numpy as np

from probe_s14_post_push_authority import score_trace


class AuthorityScoreTests(unittest.TestCase):
    def trace(self):
        return dict(active=np.ones(103,bool),alive=np.ones(103,bool),hold=np.zeros(103),
            forbidden=np.zeros(103,bool),depth=np.zeros(103),force=np.zeros(103),reward=np.zeros(103))

    def test_exact_window_and_early_window_rejected(self):
        trace = self.trace()
        trace["hold"][:40] = 1
        self.assertFalse(score_trace(trace)["short_clean_window"])
        trace["hold"][:] = 0
        trace["hold"][63:103] = 1
        self.assertTrue(score_trace(trace)["short_clean_window"])
        trace["alive"][-1] = False
        self.assertFalse(score_trace(trace)["short_clean_window"])

    def test_quality_and_inactive_samples_do_not_pass(self):
        trace = self.trace()
        trace["hold"][:] = 1
        trace["depth"][0] = .004
        self.assertFalse(score_trace(trace)["short_clean_window"])
        trace["depth"][:] = 0
        trace["forbidden"][0] = True
        self.assertFalse(score_trace(trace)["short_clean_window"])
        trace["forbidden"][:] = False
        trace["active"][:] = False
        self.assertFalse(score_trace(trace)["short_clean_window"])
        self.assertEqual(score_trace(trace)["active_steps"],0)


if __name__ == "__main__":
    unittest.main()
