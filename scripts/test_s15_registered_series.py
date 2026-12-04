import unittest
from run_s15_registered import jobs
from run_s15_registered_series import ordered_jobs, stats


class RegisteredSeriesTests(unittest.TestCase):
    def test_dependencies_precede_their_children(self):
        manifest = dict(jobs=jobs())
        for method in ("ppo","guided","residual"):
            ordered = ordered_jobs(manifest,method)
            self.assertEqual(len(ordered),6)
            seen = set()
            for name,job in ordered:
                if job["prerequisite"]:
                    self.assertIn(job["prerequisite"],seen)
                self.assertEqual(job["method"],method)
                seen.add(name)

    def test_records_regression_not_only_best(self):
        result = stats([dict(step=0,success=.5),dict(step=10,success=1.),dict(step=20,success=.25)],"success")
        self.assertEqual(result,dict(first=.5,last=.25,max=1.,best_step=10))


if __name__ == "__main__":
    unittest.main()
