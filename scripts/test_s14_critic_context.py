"""Check critic privilege cannot alter physics, actor observations or initial actions."""

import unittest
import jax
import jax.numpy as jp
import numpy as np

from run_s14_critic_context import CriticContext, extend_critic, initialize_context, BASE_INITIALIZE
from run_s14_job import CONDITIONS, make_env, runner
from run_s14_phase_guard import load_base


class CriticContextTests(unittest.TestCase):
    def test_context_physics_and_actor_isolation(self):
        inp = runner.ROOT/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        for name, spec in CONDITIONS.items():
            def fresh():
                return make_env("S07", inp/"model.xml", "residual", inp/"reference.npz", condition=name)
            plain, extended = fresh(), CriticContext(fresh(), name)
            a, b = [env.reset(jax.random.PRNGKey(140015)) for env in (plain, extended)]
            moves = [jax.jit(env.step) for env in (plain, extended)]
            for _ in range(65):
                np.testing.assert_array_equal(a.obs["state"], b.obs["state"])
                np.testing.assert_array_equal(a.obs["privileged_state"], b.obs["privileged_state"][:140])
                np.testing.assert_allclose(b.obs["privileged_state"][140:],
                    [spec["friction"]-1, spec["mass"]-1, spec["push"]/9.6], atol=1e-7)
                np.testing.assert_array_equal(a.data.integration_words, b.data.integration_words)
                np.testing.assert_array_equal(a.reward, b.reward)
                for key in a.metrics:
                    np.testing.assert_array_equal(a.metrics[key], b.metrics[key])
                a, b = [move(s, jp.zeros(17)) for move, s in zip(moves, (a, b))]
            self.assertEqual(extended.observation_size["privileged_state"], (143,))

    def test_zero_extension_preserves_actor_value_and_learns_context(self):
        inp = runner.ROOT/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        env = make_env("S07", inp/"model.xml", "residual", inp/"reference.npz", condition="mass200")
        wrapped = CriticContext(env, "mass200")
        original = load_base(inp/"initialization/params.pkl", inp)
        expanded = extend_critic(original)
        oldnet, _ = BASE_INITIALIZE(env, 0, .1)
        newnet, _ = initialize_context(wrapped, 0, .1)
        obs = env.reset(jax.random.PRNGKey(140015)).obs
        newobs = wrapped.reset(jax.random.PRNGKey(140015)).obs
        for before, after in zip(jax.tree_util.tree_leaves(original[1]), jax.tree_util.tree_leaves(expanded[1])):
            np.testing.assert_array_equal(before, after)
        oldaction = oldnet.policy_network.apply(original[0], original[1], obs)
        newaction = newnet.policy_network.apply(expanded[0], expanded[1], newobs)
        np.testing.assert_array_equal(oldaction, newaction)
        # Deployment deliberately uses the old observation interface: no domain
        # parameters, future disturbance flag, or value-network call is needed.
        policy = runner.networks.make_inference_fn(oldnet)
        key = jax.random.PRNGKey(0)
        np.testing.assert_array_equal(policy(original, deterministic=True)(obs, key)[0],
                                      policy(expanded, deterministic=True)(obs, key)[0])
        np.testing.assert_allclose(oldnet.value_network.apply(original[0], original[2], obs),
            newnet.value_network.apply(expanded[0], expanded[2], newobs), rtol=1e-6, atol=1e-5)
        gradient = jax.grad(lambda p: newnet.value_network.apply(expanded[0], p, newobs).sum())(expanded[2])
        self.assertGreater(float(jp.linalg.norm(gradient["params"]["hidden_0"]["kernel"][141])), 0.)
        self.assertEqual(original[2]["params"]["hidden_0"]["kernel"].shape, (140, 128))
        with self.assertRaises(ValueError):
            extend_critic(expanded)

    def test_interface_rejects_unregistered_or_leaked_privilege(self):
        from s14_checkpoint_interface import critic_context_metadata, CONTEXT_FIELDS
        from types import SimpleNamespace
        import copy
        context = dict(context=CONTEXT_FIELDS, actor_dim=123, critic_dim=143,
            actor_privileged_input=False, deployment_requires_context=False,
            observation_normalization=False)
        def parameters(dim):
            stats = {k: dict(state=np.zeros(123), privileged_state=np.zeros(dim))
                     for k in ("mean", "std", "summed_variance")}
            return (SimpleNamespace(**stats),
                    {"params": {"hidden_0": {"kernel": np.zeros((123, 128))}}},
                    {"params": {"hidden_0": {"kernel": np.zeros((dim, 128))}}})
        self.assertIsNone(critic_context_metadata(dict(actor_dim=123, critic_dim=140), parameters(140)))
        config = dict(actor_dim=123, critic_dim=143, critic_context=context)
        self.assertEqual(critic_context_metadata(config, parameters(143)), context)
        for field, value in (("actor_privileged_input", True), ("deployment_requires_context", True),
                             ("observation_normalization", True), ("context", ["unregistered"])):
            bad = copy.deepcopy(config)
            bad["critic_context"][field] = value
            with self.assertRaises(ValueError):
                critic_context_metadata(bad, parameters(143))
        with self.assertRaises(ValueError):
            critic_context_metadata(config, parameters(140))
        with self.assertRaises(ValueError):
            critic_context_metadata(dict(actor_dim=123, critic_dim=143), parameters(143))


if __name__ == "__main__":
    unittest.main()
