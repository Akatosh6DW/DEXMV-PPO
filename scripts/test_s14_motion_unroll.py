"""Keep transition and optimizer budgets fixed in the segment diagnostic."""

import unittest

from run_s14_motion_unroll import configure_segments


class SegmentTests(unittest.TestCase):
    def setUp(self):
        self.original = dict(num_envs=32, batch_size=32, num_minibatches=4,
            unroll_length=20, num_updates_per_batch=4, discounting=.99,
            learning_rate=3e-5, num_timesteps=20480, reward_scaling=1)

    def test_identity_and_preserved_budgets(self):
        self.assertEqual(configure_segments(self.original, 20), self.original)
        for length in (40, 80):
            updated = configure_segments(self.original, length)
            self.assertEqual(updated["unroll_length"]*updated["batch_size"], 640)
            self.assertEqual(updated["unroll_length"]*updated["batch_size"]*
                updated["num_minibatches"], 2560)
            self.assertEqual(updated["batch_size"]*updated["num_minibatches"]%32, 0)
            self.assertEqual({k:v for k,v in updated.items() if k not in
                ("unroll_length", "batch_size")}, {k:v for k,v in self.original.items()
                if k not in ("unroll_length", "batch_size")})
        self.assertEqual(self.original["batch_size"], 32)

    def test_unregistered_or_changed_geometry_rejected(self):
        for length in (0, 21, 160, 80., True):
            with self.assertRaises(ValueError):
                configure_segments(self.original, length)
        for key in ("num_envs", "batch_size", "num_minibatches", "unroll_length",
                    "num_updates_per_batch"):
            with self.assertRaises(ValueError):
                configure_segments(dict(self.original, **{key:1}), 80)


if __name__ == "__main__":
    unittest.main()
