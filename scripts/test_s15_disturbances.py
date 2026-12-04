import unittest
import numpy as np
from s15_controllers import make_env, runner
from s15_disturbances import SCHEDULES, force_at_step, validate_schedule, multi_event_metrics


class ScheduleTests(unittest.TestCase):
    def test_time_bounds_and_direction(self):
        pulses = validate_schedule(SCHEDULES["triple6"])
        np.testing.assert_array_equal(force_at_step(159, pulses), [0, 0, 0])
        np.testing.assert_array_equal(force_at_step(160, pulses), [6, 0, 0])
        np.testing.assert_array_equal(force_at_step(164, pulses), [0, 0, 0])
        np.testing.assert_array_equal(force_at_step(320, pulses), [0, 6, 0])
        np.testing.assert_array_equal(force_at_step(480, pulses), [-6, 0, 0])

    def fixture(self):
        pulses = SCHEDULES["triple6"]
        trace = dict(hold=np.ones((1, 800)), alive=np.ones((1, 800), bool),
            active=np.ones((1, 800), bool),
            applied_force=np.stack([force_at_step(s, pulses) for s in range(800)])[None])
        return trace, [dict(forbidden=False, penetration_m=.001)], pulses

    def test_all_pulses_needed(self):
        trace, episodes, pulses = self.fixture()
        result = multi_event_metrics(trace, episodes, pulses)
        self.assertEqual(result["clean_multi_event_success"], 1.)
        trace["alive"][0, 500:] = False
        self.assertEqual(multi_event_metrics(trace, episodes, pulses)["clean_multi_event_success"], 0.)

    def test_early_termination_not_vacuous_success(self):
        trace, episodes, pulses = self.fixture()
        trace["active"][0, 100:] = False
        trace["alive"][0, 100:] = False
        trace["applied_force"][0] = 0
        self.assertEqual(multi_event_metrics(trace, episodes, pulses)["clean_multi_event_success"], 0.)

    def test_hidden_force_mismatch_rejected(self):
        trace, episodes, pulses = self.fixture()
        trace["applied_force"][0, 160] = 0
        with self.assertRaises(AssertionError):
            multi_event_metrics(trace, episodes, pulses)

    def test_schedule_requires_recovery_space(self):
        with self.assertRaises(ValueError):
            validate_schedule(((750, 4, (6, 0, 0)),))
        with self.assertRaises(ValueError):
            validate_schedule(((200, 4, (6, 0, 0)), (250, 4, (0, 6, 0))))

    def test_native_boundary_receives_actual_force(self):
        import jax
        from s15_disturbances import ScheduledDisturbance
        inp = runner.ROOT/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        env = ScheduledDisturbance(make_env("S07", inp/"model.xml", "pure", inp/"reference.npz"), "triple6")
        state = env.reset(jax.random.PRNGKey(164000))
        native = env.native
        data = native.restore(np.asarray(state.data.integration_words))
        data.time = 7.95
        packed = native.pack(data)
        nxt = native.single("forced_step", packed.integration_words, packed.ctrl,
            packed.mocap_pos, np.array([99., 99., 99.]))
        np.testing.assert_array_equal(nxt.external_force, np.zeros(3))
        nxt = native.single("forced_step", nxt.integration_words, nxt.ctrl,
            nxt.mocap_pos, np.zeros(3))
        np.testing.assert_array_equal(nxt.external_force, [6., 0., 0.])


if __name__ == "__main__":
    unittest.main()
