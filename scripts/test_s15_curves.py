import unittest
from analyze_s15_curves import curve_statistics, recipe


class CurveTests(unittest.TestCase):
    def test_reward_exploration_and_curriculum_not_silently_pooled(self):
        cfg = dict(steps=20480, std=.1, learning_rate=3e-5,
                   pad_shaping=2., height_weight=5., s15={})
        for variant in (dict(std=.7), dict(acquisition_reward_variant={"weight":1}),
                dict(gravity_curriculum={"object_gravity_scale":0.}),
                dict(correction_gate_variant={"name":"phase_open"}),
                dict(contact_failure_variant={"training_only":True}),
                dict(curriculum=dict(stage="approach", training_episode_steps=40,
                     evaluation_episode_steps=800, prior_online_steps=0))):
            self.assertNotEqual(recipe(cfg), recipe(dict(cfg, **variant)))
        self.assertEqual(recipe(dict(cfg, method="ppo")), recipe(dict(cfg, method="guided")))

    def test_critic_variant_matched_by_recipe_not_parent_filename(self):
        cfg=dict(steps=20480,std=.1,learning_rate=3e-5,pad_shaping=2.,height_weight=5.,s15={})
        meta=dict(critic="parent",actor_features="fresh",actor_mean="zero",actor_exploration="same",
                  reward_changed=False,physics_changed=False,source_sha256="source",parent_checkpoint="A")
        a=dict(cfg,critic_initialization_variant=meta)
        b=dict(cfg,critic_initialization_variant=dict(meta,parent_checkpoint="B"))
        self.assertNotEqual(recipe(cfg),recipe(a))
        self.assertEqual(recipe(a),recipe(b))

    def test_nonuniform_auc_uses_actual_steps(self):
        s = curve_statistics([0, 2, 10], [0., .5, 1.])
        self.assertAlmostEqual(s["normalized_auc"], .65)

    def test_peak_is_not_sustained_threshold(self):
        s = curve_statistics([0, 10, 20], [0., 1., .5])
        self.assertIsNone(s["threshold_step"])
        self.assertEqual(s["best_step"], 10)
        self.assertEqual(s["last"], .5)

    def test_baseline_already_good(self):
        s = curve_statistics([0, 10, 20], [.75, .75, 1.])
        self.assertEqual(s["threshold_step"], 0)
        self.assertEqual(s["threshold_confirmed_at"], 10)

    def test_final_only_is_unconfirmed(self):
        self.assertFalse(curve_statistics([0, 10], [0., 1.])["reached_sustained_threshold"])

    def test_first_best_is_deterministic(self):
        self.assertEqual(curve_statistics([0, 10, 20], [.5, .5, .5])["best_step"], 0)

    def test_invalid_curves_rejected(self):
        for steps, rates in (([0, 0], [0., 1.]), ([1, 2], [0., 1.]),
                ([0, 1], [0., 2.]), ([0, 1], [0., float("nan")]), ([0], [0.])):
            with self.subTest(steps=steps, rates=rates), self.assertRaises(ValueError):
                curve_statistics(steps, rates)


if __name__ == "__main__":
    unittest.main()
