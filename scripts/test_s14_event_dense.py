"""Audit short training time limits without shortening task evaluation."""

import unittest
import jax
import jax.numpy as jp
import numpy as np

from run_s14_event_dense import training_horizon
from run_s14_condition_mixture import make_condition_domains, runner
from run_s14_mixture import balanced_wrap


class EventDenseTests(unittest.TestCase):
    def test_entry_accepts_trainer_default_action_repeat(self):
        import json
        from pathlib import Path
        import sys
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch
        import run_s14_event_dense as entry
        captured = {}
        def trainer(**kwargs):
            captured.update(kwargs)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)/"run"
            def downstream():
                output.mkdir()
                (output/"s14_config.json").write_text("{}")
                entry.mixture.runner.train.train(environment=SimpleNamespace(dt=.05), episode_length=800)
            with patch.object(sys, "argv", ["entry", "--output", str(output)]), \
                 patch.object(entry.mixture, "main", downstream), \
                 patch.object(entry.mixture.runner.train, "train", trainer):
                entry.main()
            self.assertEqual(captured["episode_length"], 240)
            self.assertEqual(json.loads((output/"event_dense_config.json").read_text())["evaluation_steps"], 800)

    def test_horizon_bounds_and_control_grid(self):
        self.assertEqual(training_horizon(12., .05), 240)
        self.assertEqual(training_horizon(40., .05), 800)
        for bad in (np.nan, np.inf, 10.2, 41., 12.011):
            with self.assertRaises(ValueError):
                training_horizon(bad, .05)

    def test_time_limit_only_changes_reset_boundary(self):
        inp = runner.ROOT/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        banks = [make_condition_domains("S07", inp, pad_shaping=2., height_weight=5., radius=.15)
                 for _ in range(2)]
        short, long = [balanced_wrap(domains[0], domains=domains, episode_length=n)
                       for domains, n in zip(banks, (240, 800))]
        keys = jax.vmap(jax.random.PRNGKey)(jp.arange(142200, 142204))
        states = [env.reset(keys) for env in (short, long)]
        steps = [jax.jit(env.step) for env in (short, long)]
        # Zero residual keeps the nominal case alive; other domains may reset
        # for actual failures in both wrappers before reaching the time limit.
        for _ in range(239):
            states = [step(state, jp.zeros((4, 17))) for step, state in zip(steps, states)]
            a, b = states
            np.testing.assert_array_equal(a.data.integration_words, b.data.integration_words)
            np.testing.assert_array_equal(a.obs["state"], b.obs["state"])
            np.testing.assert_array_equal(a.reward, b.reward)
            np.testing.assert_array_equal(a.done, b.done)
        a, b = [step(state, jp.zeros((4, 17))) for step, state in zip(steps, states)]
        self.assertEqual(float(a.info["truncation"][0]), 1.)
        self.assertEqual(float(a.info["episode_done"][0]), 1.)
        self.assertEqual(int(a.info["step"][0]), 0)
        self.assertEqual(float(b.info["truncation"][0]), 0.)
        self.assertEqual(int(b.info["step"][0]), 240)
        # Time limits preserve the real transition reward, not a fake failure.
        np.testing.assert_array_equal(a.reward[0], b.reward[0])
        self.assertEqual(float(a.info["episode_metrics"]["length"][0]), 240.)


if __name__ == "__main__":
    unittest.main()
