import unittest
from evaluate_s15 import development_seeds


class EvaluationTests(unittest.TestCase):
    def test_development_bounds(self):
        self.assertEqual(development_seeds(161000, 32), list(range(161000,161032)))
        for start, count in ((162000,1), (161000,0), (161031,2), (160999,2)):
            with self.assertRaises(ValueError):
                development_seeds(start, count)


if __name__ == "__main__":
    unittest.main()
