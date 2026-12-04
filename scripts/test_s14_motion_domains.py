"""Training allocation changes must not alter a domain's physics or controller."""

import unittest
from unittest.mock import patch

import jax
import jax.numpy as jp
import numpy as np

import run_s14_motion_domains as allocation
from run_s14_job import make_env, runner
from run_s14_latched_motion import LatchedMotionResidual
from run_s14_phase_guard import load_base


class MotionDomainTests(unittest.TestCase):
    def test_exact_allocation_metadata_and_invalid_banks(self):
        data = allocation.metadata(["push960"]*4, 32)
        self.assertEqual(data["environments_per_condition"], {"push960":32})
        self.assertEqual(data["transitions_fraction_per_condition"]["push960"], 1.)
        self.assertEqual(data["transitions_fraction_per_condition"]["nominal"], 0.)
        self.assertFalse(data["ppo_loss_changed"])
        self.assertEqual(data["evaluation_conditions"], list(allocation.mixture.CONDITIONS))
        data = allocation.metadata(list(allocation.mixture.CONDITIONS), 32)
        self.assertTrue(all(x == .25 for x in data["transitions_fraction_per_condition"].values()))
        for order in (["push960"], ["other"]*4):
            with self.assertRaises(ValueError):
                allocation.metadata(order, 32)
        with self.assertRaises(ValueError):
            allocation.metadata(["push960"]*4, 31)

    def test_independent_banks_keep_latched_controller_and_real_push(self):
        inp = runner.ROOT/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        base = load_base(inp/"initialization/params.pkl", inp)
        def composite(*args, **kwargs):
            return LatchedMotionResidual(make_env(*args, **kwargs), base)
        kwargs = dict(pad_shaping=2., height_weight=5., radius=.15)
        with patch.object(allocation.mixture, "make_env", composite):
            domains = allocation.make_domains(["push960"]*4, "S07", inp, **kwargs)
            previous = allocation.mixture.make_condition_domains("S07", inp, **kwargs)[2]
        self.assertEqual(len({id(d.mj_model) for d in domains}), 4)
        for i, env in enumerate(domains):
            self.assertEqual(env.settings["push_force"], 9.6)
            self.assertIsInstance(env.env.env, LatchedMotionResidual)
            state = env.reset(jax.random.PRNGKey(142203))
            self.assertEqual(float(state.metrics["training_domain_id"]), i)
            self.assertEqual(float(state.info["motion_latch"]), 0.)
        a, b = [env.reset(jax.random.PRNGKey(142203)) for env in (domains[2], previous)]
        moves = [jax.jit(env.step) for env in (domains[2], previous)]
        for _ in range(210):
            a, b = [move(state, jp.zeros(17)) for move,state in zip(moves,(a,b))]
            for field in ("data", "obs", "reward", "done", "metrics", "info"):
                for x,y in zip(jax.tree_util.tree_leaves(getattr(a,field)),
                               jax.tree_util.tree_leaves(getattr(b,field))):
                    np.testing.assert_array_equal(x,y)
        self.assertGreater(float(a.info["motion_latch"]), 0.)


if __name__ == "__main__":
    unittest.main()
