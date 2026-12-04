"""Development analysis cannot silently select repeats or mix runtimes."""

from copy import deepcopy
import unittest

from analyze_s14_cpu_development import validate_configs
from test_s14_feedback_pairing import fixture


class DevelopmentPairingTests(unittest.TestCase):
    def data(self):
        base = fixture(True)[0]
        base.update(seeds=list(range(140000,140016)), conditions=["nominal","friction60","push960","mass200"])
        configs = [deepcopy(base) for _ in range(4)]
        for c, sha in zip(configs,["zero","a","b","c"]):
            c["checkpoint_sha256"] = sha
        legacy = dict(deepcopy(base), method="residual", motion_residual=None, checkpoint_sha256="base")
        return configs, legacy

    def test_all_three_and_two_baselines(self):
        configs, legacy = self.data()
        validate_configs(configs, legacy, "zero", ["a","b","c"])
        with self.assertRaises(ValueError):
            validate_configs(configs[:3], legacy, "zero", ["a","b"])

    def test_reject_wrong_backend_seeds_weights_assets_or_controller(self):
        for key,value in (("backend","gpu"),("seeds",list(range(150000,150016))),
                ("checkpoint_sha256","best_other_step"),("model_assets_sha256",{}),
                ("motion_residual",{}),("feedback_ablation",True)):
            with self.subTest(key=key):
                configs, legacy = self.data()
                configs[1][key] = value
                with self.assertRaises(ValueError):
                    validate_configs(configs, legacy, "zero", ["a","b","c"])

    def test_legacy_is_not_optional_or_a_weaker_new_baseline(self):
        configs, legacy = self.data()
        legacy["checkpoint_sha256"] = "zero"
        with self.assertRaises(ValueError):
            validate_configs(configs, legacy, "zero", ["a","b","c"])


if __name__ == "__main__":
    unittest.main()
