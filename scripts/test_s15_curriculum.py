import unittest
import jax
import jax.numpy as jp
from run_s15_curriculum import configure_training
from run_s09_transition_ppo import transition_wrap
from run_s15_acquisition_reward import AcquisitionReward
from s15_controllers import make_env, runner


class CurriculumTests(unittest.TestCase):
    def test_only_training_horizon_changes(self):
        env, callback, params = object(), object(), object()
        original = dict(environment=env, policy_params_fn=callback,
                        episode_length=800, restore_params=params, num_timesteps=20480)
        configured = configure_training(original, "approach")
        self.assertEqual(original["episode_length"], 800)
        self.assertEqual(configured["episode_length"], 40)
        self.assertEqual({k:v for k,v in configured.items() if k != "episode_length"},
                         {k:v for k,v in original.items() if k != "episode_length"})

    def test_transfer_restores_parent_and_original_horizon(self):
        parent = object()
        configured = configure_training(dict(episode_length=40), "transfer", parent)
        self.assertIs(configured["restore_params"], parent)
        self.assertEqual(configured["episode_length"], 800)

    def test_invalid_parent_rejected(self):
        for stage, parent in (("transfer", None), ("approach", object()), ("unknown", None)):
            with self.assertRaises(ValueError):
                configure_training({}, stage, parent)

    def test_native_time_limit_is_preserved_as_truncation(self):
        inp = runner.ROOT/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        env = AcquisitionReward(make_env("S07", inp/"model.xml", "residual", inp/"reference.npz"), 1.)
        env = transition_wrap(env, episode_length=40, action_repeat=1)
        state = jax.jit(env.reset)(jp.stack([jax.random.PRNGKey(164003)]))
        step = jax.jit(env.step)
        for i in range(40):
            state = step(state, jp.zeros((1, 17)))
            self.assertEqual(float(state.info["truncation"][0]), float(i == 39))
        self.assertEqual(int(state.info["step"][0]), 0)
        self.assertEqual(float(state.info["episode_done"][0]), 1.)


if __name__ == "__main__":
    unittest.main()
