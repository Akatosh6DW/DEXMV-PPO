import unittest
import numpy as np
from render_s15_push import multi_endpoint


class MultiVideoTests(unittest.TestCase):
    def fixture(self):
        trace = dict(active=np.ones(800, bool), alive=np.ones(800, bool), hold=np.ones(800),
            released=np.ones(800), substep_forbidden=np.zeros(800), substep_penetration=np.zeros(800))
        events = [dict(start_sec=t, duration_sec=.2, recovery_delay_sec=0., eligible=True,
                       pulse_fully_applied=True, sustained_to_next_event_or_end=True) for t in (8.,16.,24.)]
        return trace, dict(clean_multi_event_success=True, planned_events=events)

    def test_success_shows_all_events_and_four_seconds(self):
        trace, episode = self.fixture()
        self.assertEqual(multi_endpoint(trace,episode)[0], 563)

    def test_early_failure_is_not_trimmed_to_later_event(self):
        trace, episode = self.fixture()
        episode["clean_multi_event_success"] = False
        trace["alive"][170:] = False
        trace["active"][171:] = False
        self.assertEqual(multi_endpoint(trace,episode), (170,"episode_terminated"))

    def test_loss_between_events_remains_visible(self):
        trace, episode = self.fixture()
        episode["clean_multi_event_success"] = False
        trace["hold"][300] = 0
        self.assertEqual(multi_endpoint(trace,episode)[0], 300)

    def test_failed_recovery_deadline_includes_window(self):
        trace, episode = self.fixture()
        episode["clean_multi_event_success"] = False
        episode["planned_events"][0]["recovery_delay_sec"] = None
        self.assertEqual(multi_endpoint(trace,episode)[0], 263)

    def test_inconsistent_success_rejected(self):
        trace, episode = self.fixture()
        episode["planned_events"][1]["pulse_fully_applied"] = False
        with self.assertRaises(ValueError):
            multi_endpoint(trace,episode)


if __name__ == "__main__":
    unittest.main()
