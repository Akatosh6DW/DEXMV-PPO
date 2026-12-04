"""Test scheduling and synthetic transfer validation without reading held-out data."""

import copy
import unittest

from evaluate_s15_registered_series import schedule, validate_transfer
from run_s15_registered import jobs


class RegisteredEvaluationSeriesTests(unittest.TestCase):
    def fixture(self):
        config = dict(registered_job="example", evaluation_lock_sha256="lock",
            checkpoint_sha256="weights", seeds=list(range(162000,162064)),
            schedule="triple6", backend="cpu", jax_default_matmul_precision="highest",
            jax_pmap_shmap_merge=False, training_updates=0)
        episodes = [dict(seed=s, clean_multi_event_success=(i % 2 == 0))
                    for i,s in enumerate(config["seeds"])]
        summary = dict(status="completed", training_updates=0,
                       rows=[dict(clean_multi_event_success=.5)])
        return config, summary, episodes

    def test_schedule_covers_every_task_once(self):
        for method in ("ppo", "guided", "residual"):
            entries = schedule(dict(jobs=jobs()), method)
            self.assertEqual(len(entries), 12)
            self.assertEqual(len({(n,t) for n,_,t in entries}), 12)
            self.assertTrue(all(j["method"] == method for _,j,_ in entries))
            self.assertEqual([t for _,_,t in entries], ["curves", "transfer"]*6)

    def test_valid_complete_result(self):
        config, summary, episodes = self.fixture()
        self.assertEqual(validate_transfer(config, summary, episodes, "example", "lock", "weights"),
                         {"clean_multi_event_success":.5})

    def test_rejects_incomplete_or_unpaired_result(self):
        for part, key, value in ((0,"backend","gpu"), (0,"checkpoint_sha256","changed"),
                (0,"jax_pmap_shmap_merge",True), (0,"evaluation_lock_sha256","changed"),
                (0,"seeds",[162000]), (1,"status","running"), (1,"training_updates",1),
                (1,"rows",[dict(clean_multi_event_success=1)])):
            values = list(copy.deepcopy(self.fixture()))
            values[part][key] = value
            with self.assertRaises(ValueError):
                validate_transfer(*values,"example","lock","weights")
        config, summary, episodes = self.fixture()
        episodes[-1] = episodes[0]
        with self.assertRaises(ValueError):
            validate_transfer(config,summary,episodes,"example","lock","weights")


if __name__ == "__main__":
    unittest.main()
