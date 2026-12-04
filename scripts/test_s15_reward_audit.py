import unittest
import numpy as np

from analyze_s15_reward_audit import decompose


class RewardAuditTests(unittest.TestCase):
    def fixture(self):
        return dict(active=np.array([[True,True,False]]),alive=np.array([[True,False,False]]),
            substep_forbidden=np.zeros((1,3)),substep_penetration=np.zeros((1,3)),
            pad_pair=np.array([[1,0,0]]),released=np.ones((1,3)),
            pad_audit=np.array([[[1,1,0,0,.5,.5],[0,0,1,0,.5,.5],[0,0,1,0,.5,.5]]]),
            spawn_z=np.ones((1,3)),cube_z=np.ones((1,3)),hold=np.array([[1,0,0]]),
            reward=np.array([[1.05,-2.45,0]]))

    def test_actual_components_and_terminal_mask(self):
        result,error = decompose(self.fixture(),2,5)
        self.assertLess(error,1e-12)
        np.testing.assert_allclose(result["stable"],[[.75,0,0]])
        np.testing.assert_allclose(result["terminal"],[[0,-2.5,0]])

    def test_reject_wrong_reward_or_criterion(self):
        trace = self.fixture()
        trace["reward"][0,0] += .01
        with self.assertRaisesRegex(ValueError,"reconstruction"):
            decompose(trace,2,5)
        trace = self.fixture()
        trace["pad_pair"][0,0] = 0
        with self.assertRaisesRegex(ValueError,"criterion"):
            decompose(trace,2,5)


if __name__ == "__main__":
    unittest.main()
