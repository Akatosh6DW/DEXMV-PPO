"""Protocol scheduling checks without starting simulation or training."""

import unittest
from run_s15_registered import jobs


class RegisteredProtocolTests(unittest.TestCase):
    def test_counts_budgets_and_dependencies(self):
        planned = jobs()
        self.assertEqual(len(planned), 18)
        self.assertEqual(sum(j["steps"][-1] for j in planned.values()), 2027520)
        for name, job in planned.items():
            self.assertEqual(job["steps"][0], 0)
            self.assertTrue(all(b-a == 10240 for a,b in zip(job["steps"], job["steps"][1:])))
            if job["stage"] == "adapt":
                base = planned[job["prerequisite"]]
                self.assertEqual(base["method"], job["method"])
                self.assertEqual(base["repeat"], job["repeat"])
                self.assertIn("step_000163840/params.pkl", job["args"][-1])

    def test_common_hyperparameters_and_no_heldout(self):
        for job in jobs().values():
            args = job["args"]
            for flag, value in (("--std", ".1"), ("--learning-rate", ".00003"),
                    ("--critic-lr", ".0003"), ("--eval-start", "161000"), ("--eval-count", "8")):
                self.assertEqual(args[args.index(flag)+1], value)
            bc = job["stage"] == "base" and job["method"] == "guided"
            self.assertEqual("--dataset" in args, bc)
            self.assertEqual("--bc-updates" in args, bc)


if __name__ == "__main__":
    unittest.main()
