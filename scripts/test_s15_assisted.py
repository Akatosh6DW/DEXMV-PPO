import unittest
from probe_s15_assisted import diagnostic_seeds


class AssistedTests(unittest.TestCase):
    def test_separate_diagnostic_range(self):
        self.assertEqual(diagnostic_seeds(164000,4),[164000,164001,164002,164003])
        for start,count in ((162000,4),(161000,4),(164000,0),(164031,2)):
            with self.assertRaises(ValueError):
                diagnostic_seeds(start,count)


if __name__ == "__main__":
    unittest.main()
