"""Physical isolation and event-label checks for the S14 continuation."""

import unittest

import jax
import numpy as np

from run_s14_job import CONDITIONS, event_metrics, make_env, runner
from run_s09_transition_ppo import transition_wrap
from run_s09_bc_trust import with_std
from mujoco_playground._src import wrapper
from run_s14_workspace import WorkspaceTraining
from run_s09_constrained_ppo import split_adam
from probe_s14_smooth_reference import smooth_controls


class S14Tests(unittest.TestCase):
    def test_actor_layer_intervention_does_not_mutate_original_weights(self):
        from analyze_s14_actor_drift import mixed_actor
        base = {"params": {f"hidden_{i}": {"kernel": np.array([float(i)])} for i in range(3)}}
        updated = {"params": {f"hidden_{i}": {"kernel": np.array([float(i+10)])} for i in range(3)}}
        hidden = mixed_actor(base, updated, "hidden")
        head = mixed_actor(base, updated, "head")
        for i in range(3):
            key = f"hidden_{i}"
            self.assertEqual(float(hidden["params"][key]["kernel"][0]), i+(10 if i < 2 else 0))
            self.assertEqual(float(head["params"][key]["kernel"][0]), i+(10 if i == 2 else 0))
            self.assertEqual(float(base["params"][key]["kernel"][0]), i)
        head["params"]["hidden_2"]["kernel"][0] = -100
        self.assertEqual(float(updated["params"]["hidden_2"]["kernel"][0]), 12)
        with self.assertRaises(ValueError):
            mixed_actor(base, updated, "all")

    def test_condition_margin_preserves_domain_physics_and_observations(self):
        from run_s14_condition_mixture import make_condition_domains
        from run_s14_condition_margin import margin_domains
        inp = runner.ROOT / "artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        kwargs = dict(pad_shaping=2., height_weight=5., radius=.15)
        plain = make_condition_domains("S07", inp, **kwargs)
        shaped = margin_domains(make_condition_domains, 5., "S07", inp, **kwargs)
        for first, second in zip(plain, shaped):
            a, b = [env.reset(jax.random.PRNGKey(140015)) for env in (first, second)]
            moves = [jax.jit(env.step) for env in (first, second)]
            for _ in range(65):
                a, b = [move(s, np.zeros(17, np.float32)) for move, s in zip(moves, (a, b))]
                np.testing.assert_array_equal(a.data.integration_words, b.data.integration_words)
                for key in ("state", "privileged_state"):
                    np.testing.assert_array_equal(a.obs[key], b.obs[key])
                for key in ("pad_hold_sec", "pad_success30", "training_domain_id"):
                    np.testing.assert_array_equal(a.metrics[key], b.metrics[key])
                expected = 5*first.dt*float(b.metrics["contact_margin_quality"])
                np.testing.assert_allclose(float(b.reward-a.reward), expected, atol=2e-7)
        for bad in (np.nan, np.inf, 0., 21.):
            with self.assertRaises(ValueError):
                margin_domains(make_condition_domains, bad, "S07", inp, **kwargs)

    def test_thumb_bias_changes_only_one_requested_action(self):
        from probe_s14_thumb_bias import ThumbBias
        inp = runner.ROOT / "artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        def fresh():
            return make_env("S07", inp/"model.xml", "residual", inp/"reference.npz")
        plain, biased = fresh(), ThumbBias(fresh(), -.003)
        a, b = [env.reset(jax.random.PRNGKey(140015)) for env in (plain, biased)]
        moves = [jax.jit(env.step) for env in (plain, biased)]
        action = jax.numpy.full(17, .02)
        corrected = action.at[biased.index].add(-.003/.08)
        for _ in range(65):
            a, b = moves[0](a, corrected), moves[1](b, action)
            np.testing.assert_array_equal(a.data.integration_words, b.data.integration_words)
            np.testing.assert_array_equal(a.info["requested_residual"], b.info["requested_residual"])
            for key in ("pad_hold_sec", "pad_success30"):
                np.testing.assert_array_equal(a.metrics[key], b.metrics[key])
        for bad in (np.nan, np.inf, .011):
            with self.assertRaises(ValueError):
                ThumbBias(plain, bad)

    def test_four_condition_domains_match_standalone_tasks_without_labels_in_obs(self):
        from run_s14_condition_mixture import make_condition_domains
        inp = runner.ROOT / "artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        domains = make_condition_domains("S07", inp, pad_shaping=2., height_weight=5., radius=.15)
        self.assertEqual(len({id(env.mj_model) for env in domains}), 4)
        for i, (name, domain) in enumerate(zip(CONDITIONS, domains)):
            expected = WorkspaceTraining(make_env("S07", inp/"model.xml", "residual",
                inp/"reference.npz", condition=name, pad_shaping=2., height_weight=5.), .15)
            for field in ("geom_friction", "body_mass", "body_inertia"):
                np.testing.assert_array_equal(getattr(domain.mj_model, field), getattr(expected.mj_model, field))
            self.assertEqual(domain.settings["push_force"], CONDITIONS[name]["push"])
            a, b = [env.reset(jax.random.PRNGKey(140015)) for env in (domain, expected)]
            self.assertEqual(float(a.metrics["training_domain_id"]), i)
            np.testing.assert_array_equal(a.obs["state"], b.obs["state"])
            np.testing.assert_array_equal(a.obs["privileged_state"], b.obs["privileged_state"])
        self.assertEqual(domains[1].settings["push_force"], 0.)

    def test_contact_margin_rewards_interior_without_reclassifying_success(self):
        from run_s14_pad_margin import PadMarginReward, geometric_quality
        point = np.array([0., 0., .04])
        self.assertGreater(geometric_quality(point, [-.85, .49, 0], 0),
                           geometric_quality(point, [-.81, .538, 0], 0))
        self.assertEqual(geometric_quality(point, [-1., 0., 0.], 0, tip=False), 0)
        inp = runner.ROOT / "artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        def fresh():
            return make_env("S07", inp/"model.xml", "residual", inp/"reference.npz",
                condition="push960", pad_shaping=2., height_weight=5.)
        plain, shaped = fresh(), PadMarginReward(fresh())
        a, b = [env.reset(jax.random.PRNGKey(140015)) for env in (plain, shaped)]
        moves = [jax.jit(env.step) for env in (plain, shaped)]
        bonus = 0.
        for _ in range(220):
            a, b = [move(state, np.zeros(17, np.float32)) for move, state in zip(moves, (a, b))]
            np.testing.assert_array_equal(a.data.integration_words, b.data.integration_words)
            np.testing.assert_array_equal(a.obs["state"], b.obs["state"])
            np.testing.assert_array_equal(a.obs["privileged_state"], b.obs["privileged_state"])
            np.testing.assert_array_equal(a.data.pad_audit, b.data.pad_audit)
            for key in ("pad_success30", "pad_hold_sec", "substep_forbidden", "substep_penetration"):
                np.testing.assert_array_equal(a.metrics[key], b.metrics[key])
            expected = 5*plain.dt*float(b.metrics["contact_margin_quality"])
            self.assertTrue(0 <= expected <= 5*plain.dt)
            np.testing.assert_allclose(float(b.reward-a.reward), expected, atol=2e-7)
            bonus += expected
        self.assertGreater(bonus, 0.)

    def test_critic_warmup_freezes_actor_and_moments_then_matches_fresh_adam(self):
        from brax.training.agents.ppo.losses import PPONetworkParams
        import optax
        from run_s14_critic_warmup import warmup_adam
        params = PPONetworkParams(policy={"w":jax.numpy.array([1., 2.])},
                                  value={"w":jax.numpy.array([3., 4.])})
        original_policy = params.policy
        optimizer = warmup_adam(.01, .1, 3)
        state = optimizer.init(params)
        update = jax.jit(optimizer.update)
        for i in range(3):
            grad = jax.tree_util.tree_map(lambda x:jax.numpy.ones_like(x)*(-10-i), params)
            change, state = update(grad, state, params)
            params = optax.apply_updates(params, change)
            np.testing.assert_array_equal(params.policy["w"], original_policy["w"])
        self.assertGreater(float(params.value["w"][0]), 3.)
        grad = jax.tree_util.tree_map(jax.numpy.ones_like, params)
        actual, _ = update(grad, state, params)
        fresh = optax.adam(.01)
        expected, _ = fresh.update(grad.policy, fresh.init(original_policy), original_policy)
        np.testing.assert_allclose(actual.policy["w"], expected["w"], atol=1e-8)

    def test_frozen_feedback_captures_action_without_changing_prefix(self):
        from evaluate_s14 import FrozenResidual
        inp = runner.ROOT / "artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        def fresh():
            return make_env("S07", inp/"model.xml", "residual", inp/"reference.npz")
        plain, frozen = fresh(), FrozenResidual(fresh(), .1)
        a, b = [env.reset(jax.random.PRNGKey(141900)) for env in (plain, frozen)]
        move_a, move_b = jax.jit(plain.step), jax.jit(frozen.step)
        captured = np.full(17, .02, np.float32)
        for i in range(5):
            proposal = np.full(17, .01*i, np.float32)
            a = move_a(a, proposal if i < 2 else captured)
            b = move_b(b, proposal)
            np.testing.assert_array_equal(a.data.integration_words, b.data.integration_words)
            np.testing.assert_array_equal(a.info["requested_residual"], b.info["requested_residual"])
        np.testing.assert_array_equal(b.info["diagnostic_frozen_residual"], captured)

    def test_grip_offset_gate_and_applied_targets(self):
        from probe_s14_grip_margin import GripOffset
        inp = runner.ROOT / "artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        def fresh():
            return make_env("S07", inp/"model.xml", "residual", inp/"reference.npz")
        plain, offset = fresh(), GripOffset(fresh(), .02)
        a, b = [env.reset(jax.random.PRNGKey(141900)) for env in (plain, offset)]
        move_a, move_b = jax.jit(plain.step), jax.jit(offset.step)
        for i in range(65):
            action = np.zeros(17, np.float32)
            if i >= 60:
                action[offset.indices] = .25
            a, b = move_a(a, action), move_b(b, np.zeros(17, np.float32))
            np.testing.assert_array_equal(a.data.integration_words, b.data.integration_words)
            np.testing.assert_array_equal(a.info["requested_residual"], b.info["requested_residual"])

    def test_position_reward_preserves_physics_and_observations(self):
        from run_s14_position_reward import PositionRetention
        inp = runner.ROOT / "artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        def fresh():
            return make_env("S07", inp/"model.xml", "residual", inp/"reference.npz",
                            condition="push960", pad_shaping=2., height_weight=5.)
        plain, shaped = fresh(), PositionRetention(fresh())
        states = [env.reset(jax.random.PRNGKey(140001)) for env in (plain, shaped)]
        steps = [jax.jit(env.step) for env in (plain, shaped)]
        bonus = 0.
        for _ in range(220):
            states = [step(state, np.zeros(17, np.float32)) for step, state in zip(steps, states)]
            a, b = states
            np.testing.assert_array_equal(a.data.integration_words, b.data.integration_words)
            np.testing.assert_array_equal(a.obs["state"], b.obs["state"])
            np.testing.assert_array_equal(a.obs["privileged_state"], b.obs["privileged_state"])
            for key in ("pad_success30", "pad_hold_sec", "substep_forbidden", "substep_penetration"):
                np.testing.assert_array_equal(a.metrics[key], b.metrics[key])
            expected = 5 * plain.dt * float(b.metrics["position_retention"])
            np.testing.assert_allclose(float(b.reward-a.reward), expected, atol=2e-7, rtol=1e-6)
            bonus += expected
        self.assertGreater(bonus, 0.)

    def test_mixture_preserves_requested_push_condition(self):
        from run_s14_mixture import make_domains
        inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
        domains = make_domains("S07", inp, [1., .6], condition="push960",
            pad_shaping=2., height_weight=5., radius=.15)
        for friction, env in zip([1., .6], domains):
            self.assertEqual(env.settings["push_force"], 9.6)
            expected = make_env("S07", inp/"model.xml", "residual", inp/"reference.npz",
                condition="push960", friction_override=friction, pad_shaping=2., height_weight=5.)
            np.testing.assert_array_equal(env.mj_model.geom_friction, expected.mj_model.geom_friction)
            np.testing.assert_array_equal(env.mj_model.body_mass, expected.mj_model.body_mass)
        self.assertIsNot(domains[0].mj_model, domains[1].mj_model)

    def test_contact_model_transfer_is_explicit_and_preserves_physical_parameters(self):
        import json
        import tempfile
        from pathlib import Path
        from prepare_s14_contact_model import prepare
        from s13_runtime import digest
        inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
        source = inp.parent / "train/residual_s7101/step_000061440/params.pkl"
        before = digest(inp/"model.xml")
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/"new"
            checkpoint = prepare(inp, source, output)
            self.assertEqual(digest(checkpoint), digest(source))
            self.assertEqual(digest(output/"reference.npz"), digest(inp/"reference.npz"))
            self.assertEqual(digest(inp/"model.xml"), before)
            env = make_env("S07", output/"model.xml", "residual", output/"reference.npz")
            self.assertEqual(env.n_substeps, 50)
            self.assertEqual(env.dt, .05)
            self.assertEqual(env.mj_model.opt.noslip_iterations, 3)
            self.assertFalse(json.loads((output/"transfer.json").read_text())["weights_changed"])

    def test_height_weight_changes_only_reward(self):
        inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
        envs = [make_env("S07", inp/"model.xml", "residual", inp/"reference.npz",
                        height_weight=w) for w in (5., 15.)]
        states = [env.reset(jax.random.PRNGKey(141401)) for env in envs]
        steps = [jax.jit(env.step) for env in envs]
        total_bonus = 0.
        for _ in range(70):
            states = [step(state, np.zeros(17, np.float32)) for step, state in zip(steps, states)]
            a, b = states
            np.testing.assert_array_equal(a.data.integration_words, b.data.integration_words)
            np.testing.assert_array_equal(a.obs["state"], b.obs["state"])
            expected = 10 * envs[0].dt * float(a.metrics["pad_height_retention"])
            np.testing.assert_allclose(float(b.reward-a.reward), expected, atol=2e-7, rtol=1e-6)
            total_bonus += expected
        self.assertGreater(total_bonus, 0.)

    def test_phase_guard_preserves_base_and_has_explicit_switch(self):
        from run_s14_phase_guard import PhaseGuard, load_base
        inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
        checkpoint = inp.parent / "train/residual_s7101/step_000061440/params.pkl"
        params = load_base(checkpoint, inp)
        def fresh():
            return make_env("S07", inp/"model.xml", "residual", inp/"reference.npz")
        plain, guarded = fresh(), PhaseGuard(fresh(), params, switch_sec=.1)
        state, reference = guarded.reset(jax.random.PRNGKey(145)), plain.reset(jax.random.PRNGKey(145))
        policy = guarded.base_policy
        step, original = jax.jit(guarded.step), jax.jit(plain.step)
        base_step = jax.jit(lambda s: plain.step(s, policy(s.obs, jax.random.PRNGKey(0))[0]))
        for i in range(5):
            alternate = np.full(17, .13, np.float32)
            state = step(state, alternate)
            reference = base_step(reference) if i < 2 else original(reference, alternate)
            for x, y in zip(jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(reference)):
                np.testing.assert_array_equal(x, y)

    def test_balanced_domains_match_independent_physics_through_timeouts(self):
        from run_s14_mixture import DomainLabel, balanced_wrap
        inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
        def fresh(friction):
            env = make_env("S07", inp/"model.xml", "residual", inp/"reference.npz",
                           friction_override=friction, pad_shaping=2., height_weight=5.)
            return DomainLabel(WorkspaceTraining(env), friction)
        domains = [fresh(1.), fresh(.8)]
        mixed = balanced_wrap(domains[0], domains=domains, episode_length=3)
        singles = [transition_wrap(fresh(friction), episode_length=3) for friction in (1., .8)]
        keys = jax.random.split(jax.random.PRNGKey(145), 2)
        state = mixed.reset(keys)
        parts = [env.reset(keys[i:i+1]) for i, env in enumerate(singles)]
        move = jax.jit(mixed.step)
        moves = [jax.jit(env.step) for env in singles]
        for _ in range(7):
            state = move(state, np.zeros((2,17), np.float32))
            parts = [fn(part, np.zeros((1,17), np.float32)) for fn, part in zip(moves, parts)]
            expected = jax.tree_util.tree_map(lambda *x: np.concatenate(x), *parts)
            for x, y in zip(jax.tree_util.tree_leaves(state), jax.tree_util.tree_leaves(expected)):
                np.testing.assert_array_equal(x, y)
            np.testing.assert_allclose(state.metrics["training_friction"], [1., .8])

    def test_finger_retiming_preserves_endpoints_and_unselected_joints(self):
        from probe_s14_finger_timing import finger_timing
        time = np.linspace(0, 1.5, 31)
        ctrl = np.random.default_rng(14).uniform(-.5, .5, (31, 17))
        np.testing.assert_array_equal(finger_timing(ctrl, time, 0, 0), ctrl)
        result = finger_timing(ctrl, time, .3, -.3)
        np.testing.assert_array_equal(result[[0, -1]], ctrl[[0, -1]])
        np.testing.assert_array_equal(result[:, :7], ctrl[:, :7])
        self.assertTrue(np.all(result >= ctrl.min(axis=0)))
        self.assertTrue(np.all(result <= ctrl.max(axis=0)))
        with self.assertRaises(ValueError):
            finger_timing(ctrl, time, 1, 0)

    def test_wrist_excursion_does_not_change_fingers(self):
        from probe_s14_wrist_reference import wrist_controls
        ctrl = np.random.default_rng(14).uniform(-.5, .5, (31, 17))
        result = wrist_controls(ctrl, 0)
        np.testing.assert_array_equal(result[:, 1:], ctrl[:, 1:])
        np.testing.assert_array_equal(result[:, 0], ctrl[0, 0])

    def test_paired_comparison_counts_regressions(self):
        from analyze_s14 import paired_counts
        result = paired_counts([True, True, False, False], [False, True, True, True])
        self.assertEqual((result["wins"], result["losses"]), (2, 1))
        self.assertEqual(result["difference"], .25)
        unchanged = paired_counts([True, False], [True, False])
        self.assertEqual(unchanged["paired_bootstrap_ci95"], [0., 0.])
        self.assertEqual(unchanged["exact_discordance_p"], 1.)

    def test_training_friction_override_keeps_other_physics(self):
        inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
        args = ("S07", inp / "model.xml", "residual", inp / "reference.npz")
        a = make_env(*args)
        b = make_env(*args, friction_override=.8)
        physical = a.mj_model.geom_contype != 0
        np.testing.assert_allclose(b.mj_model.geom_friction[physical, 0],
                                   .8*a.mj_model.geom_friction[physical, 0])
        np.testing.assert_array_equal(b.mj_model.geom_friction[:, 1:], a.mj_model.geom_friction[:, 1:])
        np.testing.assert_array_equal(b.mj_model.body_mass, a.mj_model.body_mass)
        np.testing.assert_array_equal(b.reference_ctrl, a.reference_ctrl)
        with self.assertRaises(ValueError):
            make_env(*args, friction_override=0)

    def test_transfer_preserves_weight_and_source_provenance(self):
        import json
        import tempfile
        from pathlib import Path
        from run_s14_prior_transfer import prepare
        from s13_runtime import digest
        inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
        checkpoint = inp.parent / "train/residual_s7101/step_000061440/params.pkl"
        original_hash = digest(inp / "reference.npz")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with np.load(inp / "reference.npz", allow_pickle=False) as source:
                packet = dict(source)
            np.savez_compressed(tmp / "reference.npz", **packet,
                                unsmoothed_reference_sha256=original_hash)
            target = prepare(inp, tmp / "reference.npz", checkpoint, tmp / "transfer")
            self.assertEqual(digest(target), digest(checkpoint))
            manifest = json.loads((tmp / "transfer/transfer.json").read_text())
            self.assertEqual(manifest["source_reference_sha256"], original_hash)
            self.assertFalse(manifest["weights_changed"])
            self.assertEqual(digest(inp / "reference.npz"), original_hash)

    def test_reference_smoothing_endpoints_identity_and_curvature(self):
        rng = np.random.default_rng(14)
        ctrl = rng.uniform(-.5, .5, size=(31, 17))
        np.testing.assert_array_equal(smooth_controls(ctrl, 0, -1, 1), ctrl)
        result = smooth_controls(ctrl, 10, -1, 1)
        np.testing.assert_array_equal(result[[0,-1]], ctrl[[0,-1]])
        self.assertLess(np.linalg.norm(np.diff(result, n=2, axis=0)),
                        np.linalg.norm(np.diff(ctrl, n=2, axis=0)))
        self.assertTrue(np.all(np.abs(result) <= 1))

    def test_separate_critic_rate_does_not_change_actor_update(self):
        import jax.numpy as jp
        import optax
        from brax.training.agents.ppo.losses import PPONetworkParams
        params = PPONetworkParams(policy=dict(w=jp.ones(2)), value=dict(w=jp.ones(3)))
        grad = jax.tree_util.tree_map(jp.ones_like, params)
        ordinary, split = optax.adam(3e-5), split_adam(3e-5, 3e-4)
        a, _ = ordinary.update(grad, ordinary.init(params), params)
        b, _ = split.update(grad, split.init(params), params)
        np.testing.assert_array_equal(a.policy["w"], b.policy["w"])
        np.testing.assert_allclose(b.value["w"], a.value["w"]*10, rtol=1e-6)

    def test_workspace_failure_boundary_and_penalty(self):
        inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
        env = make_env("S07", inp / "model.xml", "residual", inp / "reference.npz",
                       condition="friction60", pad_shaping=2., height_weight=5.)
        guarded = WorkspaceTraining(env)
        state = env.reset(jax.random.PRNGKey(141000))
        same = guarded.terminate_escape(state)
        self.assertEqual(float(same.done), 0)
        self.assertEqual(float(same.reward), float(state.reward))
        qpos = state.data.qpos.at[env._cube_qids[0]].add(.2)
        outside = state.replace(data=env._forward_physics(state.data.replace(qpos=qpos)))
        failed = guarded.terminate_escape(outside)
        self.assertEqual(float(failed.done), 1)
        self.assertAlmostEqual(float(failed.reward), float(state.reward)-2.5)
        twice = guarded.terminate_escape(failed)
        self.assertEqual(float(twice.reward), float(failed.reward))
        a, b = state, guarded.reset(jax.random.PRNGKey(141000))
        fa, fb = jax.jit(env.step), jax.jit(guarded.step)
        for _ in range(4):
            a, b = fa(a, np.zeros(17, np.float32)), fb(b, np.zeros(17, np.float32))
            for x, y in zip(jax.tree_util.tree_leaves((a.data, a.obs, a.reward, a.done)),
                            jax.tree_util.tree_leaves((b.data, b.obs, b.reward, b.done))):
                np.testing.assert_array_equal(x, y)

    def test_exploration_override_preserves_mean_and_value(self):
        import pickle
        path = runner.ROOT / "artifacts/orca_benchmark_suite/S07/train/residual_s7101/step_000061440/params.pkl"
        params = pickle.loads(path.read_bytes())
        updated = with_std(params, .03)
        head, new = params[1]["params"]["hidden_2"], updated[1]["params"]["hidden_2"]
        for field in ("kernel", "bias"):
            np.testing.assert_array_equal(np.asarray(head[field])[..., :17], np.asarray(new[field])[..., :17])
        np.testing.assert_array_equal(np.asarray(new["kernel"])[..., 17:], 0)
        np.testing.assert_allclose(np.logaddexp(0, np.asarray(new["bias"])[17:]) + .001, .03, atol=1e-7)
        for x, y in zip(jax.tree_util.tree_leaves(params[2]), jax.tree_util.tree_leaves(updated[2])):
            np.testing.assert_array_equal(x, y)

    def test_real_task_timeout_preserves_physics(self):
        inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
        def fresh():
            return make_env("S07", inp / "model.xml", "residual", inp / "reference.npz",
                            condition="friction60", pad_shaping=2., height_weight=5.)
        old = wrapper.wrap_for_brax_training(fresh(), full_reset=True, episode_length=3)
        fixed = transition_wrap(fresh(), episode_length=3)
        keys = jax.random.split(jax.random.PRNGKey(14010), 2)
        a, b = old.reset(keys), fixed.reset(keys)
        step_a, step_b = jax.jit(old.step), jax.jit(fixed.step)
        for i in range(6):
            a = step_a(a, np.zeros((2, 17), np.float32))
            b = step_b(b, np.zeros((2, 17), np.float32))
            for x, y in zip(jax.tree_util.tree_leaves((a.data, a.obs, a.reward, a.done)),
                            jax.tree_util.tree_leaves((b.data, b.obs, b.reward, b.done))):
                np.testing.assert_array_equal(x, y)
            if i in (2, 5):
                np.testing.assert_array_equal(a.info["truncation"], 0)
                np.testing.assert_array_equal(b.info["truncation"], 1)

    def test_separate_models_and_physical_change(self):
        inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
        args = ("S07", inp / "model.xml", "residual", inp / "reference.npz")
        nominal = make_env(*args, pad_shaping=2., height_weight=5.)
        low = make_env(*args, condition="friction60", pad_shaping=2., height_weight=5.)
        self.assertIsNot(nominal.native.model, low.native.model)
        np.testing.assert_allclose(low.mj_model.geom_friction[:, 0],
            nominal.mj_model.geom_friction[:, 0] * np.where(nominal.mj_model.geom_contype != 0, .6, 1))
        np.testing.assert_array_equal(low.mj_model.body_mass, nominal.mj_model.body_mass)
        for env in (nominal, low):
            state = jax.jit(env.reset)(jax.random.PRNGKey(140000))
            nxt = jax.jit(env.step)(state, np.zeros(17, np.float32))
            self.assertTrue(np.isfinite(np.asarray(nxt.obs["state"])).all())
            self.assertEqual(int(nxt.info["step"]), 1)
            self.assertEqual(nxt.obs["state"].shape, (123,))
        self.assertEqual(nominal.residual_bound, .08)
        self.assertEqual(CONDITIONS["nominal"]["friction"], 1.)

    def test_recovery_and_deadline(self):
        trace = {k: np.ones((4, 800)) for k in ("hold", "alive", "active")}
        trace["hold"][1, 200:264] = 0
        trace["hold"][2, 200:265] = 0
        trace["hold"][3, 199] = 0
        episodes = [{} for _ in range(4)]
        event_metrics(trace, episodes, "push960")
        self.assertTrue(episodes[0]["maintained"])
        self.assertFalse(episodes[0]["recovered"])
        self.assertTrue(episodes[1]["recovered"])
        self.assertEqual(episodes[1]["recovery_delay_sec"], 3.)
        self.assertFalse(episodes[2]["post_event_success"])
        self.assertFalse(episodes[3]["pre_event_valid"])
        self.assertFalse(episodes[3]["post_event_success"])

    def test_sustained_event_requires_no_later_loss_and_clean_contact(self):
        trace = {k: np.ones((4, 800)) for k in ("hold", "alive", "active")}
        trace["hold"][1:, 200:210] = 0
        trace["hold"][2, 500] = 0
        episodes = [dict(forbidden=False, penetration_m=.001) for _ in range(4)]
        episodes[3]["forbidden"] = True
        event_metrics(trace, episodes, "push960")
        self.assertEqual([e["post_event_success"] for e in episodes], [True]*4)
        self.assertEqual([e["clean_sustained_post_event_success"] for e in episodes],
                         [True, True, False, False])
        self.assertEqual([e["clean_sustained_recovery"] for e in episodes],
                         [False, True, False, False])

    def test_later_loss_is_not_recovery(self):
        trace = {k: np.ones((1, 800)) for k in ("hold", "alive", "active")}
        trace["hold"][0, 280] = 0
        episodes = [{}]
        event_metrics(trace, episodes, "push960")
        self.assertTrue(episodes[0]["post_event_success"])
        self.assertFalse(episodes[0]["maintained"])
        self.assertFalse(episodes[0]["recovered"])


if __name__ == "__main__":
    unittest.main()
