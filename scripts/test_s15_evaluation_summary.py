import unittest
from summarize_s15_evaluation import paired_outcomes


class PairTests(unittest.TestCase):
    def test_pairs_by_seed_not_file_order(self):
        old = [dict(seed=161000, success30=False), dict(seed=161001, success30=True)]
        new = [dict(seed=161001, success30=False), dict(seed=161000, success30=True)]
        _, _, _, result = paired_outcomes(old, new, "success30")
        self.assertEqual(result["gained"], [161000])
        self.assertEqual(result["lost"], [161001])

    def test_duplicates_and_held_out_are_rejected(self):
        for rows in ([dict(seed=161000, success30=True)]*2,
                     [dict(seed=162000, success30=True)]):
            with self.assertRaises(ValueError):
                paired_outcomes(rows, rows, "success30")


if __name__ == "__main__":
    unittest.main()
