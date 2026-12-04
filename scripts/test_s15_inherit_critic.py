from pathlib import Path
import pickle
import unittest

import jax
import numpy as np
from run_s15_inherit_critic import inherit_critic


class CriticTests(unittest.TestCase):
    def test_only_critic_is_replaced(self):
        root=Path(__file__).resolve().parents[1]/"artifacts/orca_benchmark_suite/S15"
        initial=pickle.loads((root/"A02_adapt_guided_transition_s16002_initialization/params.pkl").read_bytes())
        parent=pickle.loads((root/"B01_base_guided_transition_s16001/step_000020480/params.pkl").read_bytes())
        result=inherit_critic(initial,parent)
        for a,b in zip(jax.tree_util.tree_leaves(initial[:2]),jax.tree_util.tree_leaves(result[:2])):
            np.testing.assert_array_equal(a,b)
        for a,b in zip(jax.tree_util.tree_leaves(parent[2]),jax.tree_util.tree_leaves(result[2])):
            np.testing.assert_array_equal(a,b)
        self.assertTrue(any(not np.array_equal(a,b) for a,b in zip(
            jax.tree_util.tree_leaves(initial[2]),jax.tree_util.tree_leaves(result[2]))))
        self.assertIsNot(result[2],parent[2])


if __name__ == "__main__":
    unittest.main()
