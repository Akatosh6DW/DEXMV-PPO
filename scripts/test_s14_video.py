"""Endpoint checks: do not trim away the recorded cause of event failure."""

import unittest

import numpy as np

from render_s14_push import endpoint


class VideoTests(unittest.TestCase):
    def fixture(self):
        trace = dict(active=np.ones(800, bool), alive=np.ones(800, bool),
            released=np.ones(800), hold=np.ones(800), substep_forbidden=np.zeros(800),
            substep_penetration=np.zeros(800))
        episode = dict(clean_sustained_post_event_success=False, pre_event_valid=True,
                       recovery_delay_sec=.05)
        return trace, episode

    def test_success_includes_four_seconds_after_recovery_start(self):
        trace, episode = self.fixture()
        episode["clean_sustained_post_event_success"] = True
        self.assertEqual(endpoint(trace, episode)[0], 284)

    def test_terminal_frame_is_included(self):
        trace, episode = self.fixture()
        trace["alive"][207:] = False
        trace["active"][208:] = False
        self.assertEqual(endpoint(trace, episode)[0], 207)

    def test_failed_recovery_includes_entire_latest_window(self):
        trace, episode = self.fixture()
        episode["recovery_delay_sec"] = None
        self.assertEqual(endpoint(trace, episode), (303, "no_valid_window_by_deadline"))

    def test_late_failure_not_hidden_by_early_valid_window(self):
        trace, episode = self.fixture()
        trace["hold"][500] = 0
        self.assertEqual(endpoint(trace, episode), (500, "lost_valid_hold_after_first_window"))

    def test_quality_failure_precedes_later_drop(self):
        trace, episode = self.fixture()
        trace["substep_penetration"][80] = .004
        trace["alive"][207:] = False
        self.assertEqual(endpoint(trace, episode), (80, "first_contact_quality_violation"))


if __name__ == "__main__":
    unittest.main()
