import copy
from pathlib import Path
import pickle
import unittest

import jax.numpy as jp
from probe_s15_exploration import unchanged_mean, noise_levels
from run_s09_bc_trust import with_std


class ExplorationTests(unittest.TestCase):
    def test_noise_bounds(self):
        self.assertEqual(noise_levels([.003,.01]),[.003,.01])
        for bad in ([],[.001],[float("nan")],[.03,.03],[1.]):
            with self.assertRaises(ValueError):
                noise_levels(bad)

    def test_real_bc_scale_ablation_preserves_mean_and_critic(self):
        path=Path(__file__).resolve().parents[1]/"artifacts/orca_benchmark_suite/S15/B01_base_guided_transition_s16001/step_000000000/params.pkl"
        params=pickle.loads(path.read_bytes())
        changed=with_std(params,.03)
        unchanged_mean(params,changed)
        tampered=copy.deepcopy(changed)
        head=tampered[1]["params"]["hidden_2"]
        head["bias"]=jp.asarray(head["bias"]).at[0].add(.01)
        with self.assertRaises(AssertionError):
            unchanged_mean(params,tampered)


if __name__ == "__main__":
    unittest.main()
