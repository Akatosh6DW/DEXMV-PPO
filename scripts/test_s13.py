"""Focused tests for frozen-state branching; requires local S07 assets."""

import copy
import unittest

import jax
import numpy as np

from s13_runtime import Runtime
from run_s13_e2 import orthogonal_directions, branch, prefix, qualifies, outcome


class BranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime=Runtime("S07")

    def test_snapshot_rng_and_state(self):
        rt=self.runtime
        state=rt.reset(133000)
        rng=np.random.default_rng(54)
        snap=rt.snapshot(state,rng)
        expected=rng.normal(size=17)
        rt.step(state,rt.action(state))
        restored,new_rng=rt.restore(snap)
        np.testing.assert_array_equal(new_rng.normal(size=17),expected)
        for x,y in zip(jax.tree_util.tree_leaves(state),jax.tree_util.tree_leaves(restored)):
            np.testing.assert_array_equal(x,y)

    def test_snapshot_rejects_other_exogenous_condition(self):
        rt=self.runtime
        snap=rt.snapshot(rt.reset(133000),np.random.default_rng(1))
        bad=copy.deepcopy(snap)
        bad["identity"]["condition"]["push"]=9
        with self.assertRaises(ValueError):rt.restore(bad)

    def test_effective_target_matches_applied_with_slew(self):
        rt=self.runtime
        state=rt.reset(133000)
        for sign in (-1,1):
            action=np.full(17,sign,dtype=np.float32)
            expected=rt.target_fn(state,action)
            nxt=rt.step(state,action)
            np.testing.assert_allclose(expected,nxt.data.ctrl,atol=2e-7,rtol=0)
            self.assertLessEqual(float(np.max(np.abs(np.asarray(expected)-np.asarray(state.data.ctrl)))),.100001)

    def test_orthogonal_first_step_probe(self):
        rt=self.runtime
        snap=rt.snapshot(rt.reset(133000),np.random.default_rng(2))
        directions=orthogonal_directions(99)
        np.testing.assert_allclose(directions@directions.T,np.eye(4),atol=1e-12)
        first=branch(rt,snap,directions[0],1,.12,8)
        repeat=branch(rt,snap,directions[0],1,.12,8)
        np.testing.assert_array_equal(first["first_hand"],repeat["first_hand"])
        self.assertEqual(prefix(first,8)["J"],prefix(repeat,8)["J"])
        self.assertGreater(first["probe_amplitude_actual"],0)
        self.assertEqual(first["actual_steps"],8)

    def test_post_push_anchor_is_not_terminal(self):
        self.assertTrue(qualifies("post_push",dict(step=204,dropped=False),0))
        self.assertFalse(qualifies("post_push",dict(step=204,dropped=True),0))

    def test_terminal_prefix_is_absorbing_not_repeated_penalty(self):
        result=dict(trace=[dict(reward=-2.5,height_loss=.06,speed=1.,valid=False,
            dropped=True,penetration=0.,forbidden=False)])
        value=prefix(result,40)
        self.assertEqual(value["J"],-2.5)
        self.assertEqual(value["actual_steps"],1)
        self.assertTrue(value["absorbing_after_drop"])

    def test_recovery_deadline_and_two_second_hold(self):
        rows=[dict(step=k,valid=k>=265,dropped=False,height_loss=0.) for k in range(205,305)]
        result=outcome(rows,204)
        self.assertTrue(result["post_event_success"])
        self.assertEqual(result["recovery_time_s"],3.)
        rows[-1]["valid"]=False
        self.assertFalse(outcome(rows,204)["post_event_success"])

    def test_recovery_after_deadline_is_censored(self):
        rows=[dict(step=k,valid=k>=266,dropped=False,height_loss=0.) for k in range(205,306)]
        self.assertTrue(outcome(rows,204)["censored"])


if __name__=="__main__":unittest.main()
