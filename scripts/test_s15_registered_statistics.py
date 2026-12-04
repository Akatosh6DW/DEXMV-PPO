import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import analyze_s15_registered as module
from analyze_s15_registered import case_auc, holm, paired_inference


class RegisteredStatisticsTests(unittest.TestCase):
    def test_start_advantage_is_not_gain(self):
        outcomes = np.ones((3,3,4))
        np.testing.assert_array_equal(case_auc([0,1,4],outcomes), np.ones((3,4)))
        np.testing.assert_array_equal(case_auc([0,1,4],outcomes,True), np.zeros((3,4)))

    def test_unequal_step_spacing(self):
        outcomes = np.broadcast_to(np.array([0,1,0])[None,:,None], (3,3,4))
        np.testing.assert_allclose(case_auc([0,1,4],outcomes), .5)
        with self.assertRaises(ValueError):
            case_auc([0,1,1],outcomes)
        with self.assertRaises(ValueError):
            case_auc([0,1,float("inf")],outcomes)

    def test_three_seeds_cannot_claim_significance(self):
        result = paired_inference(np.ones((3,64)),samples=100)
        self.assertEqual(result["exact_seed_sign_p"], .25)
        self.assertEqual(result["mean_difference"],1.)
        self.assertEqual(paired_inference(np.zeros((3,64)),samples=100)["exact_seed_sign_p"],1.)

    def test_holm_order_and_monotonicity(self):
        np.testing.assert_allclose(holm([.03,.01,.9,.04]),[.09,.04,.9,.09])
        with self.assertRaises(ValueError):
            holm([float("nan")])

    def fixture(self, root):
        name = "synthetic_fixture_not_a_training_run"
        directory = root/"heldout"/name
        directory.mkdir(parents=True)
        steps = module.checkpoint_steps("base")
        seeds = list(range(162000,162064))
        config = dict(evaluation_lock_sha256="test",registered_job=name,seeds=seeds,
            checkpoint_steps=steps,backend="cpu",conditions=["nominal","push960"])
        (directory/"config.json").write_text(json.dumps(config))
        rows = []
        for step in steps:
            checkpoint = root/name/f"step_{step:09d}/params.pkl"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"Synthetic hash fixture only, never loaded as a policy")
            for condition,metric in (("nominal","success30"),("push960","clean_sustained_post_event_success")):
                folder = directory/f"step_{step:09d}"/condition
                folder.mkdir(parents=True)
                (folder/"episodes.json").write_text(json.dumps([{ "seed":s,metric:True} for s in seeds]))
                (folder/"provenance.json").write_text(json.dumps(dict(checkpoint_sha256=module.digest(checkpoint))))
                rows.append(dict(step=step,condition=condition,**{metric:1.}))
        (directory/"summary.json").write_text(json.dumps(dict(status="completed",rows=rows)))
        return name,directory

    def test_episode_identity_and_aggregate_checks(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(module,"OUT",Path(tmp)):
            name,directory = self.fixture(Path(tmp))
            measured,_ = module.read_job(name,dict(stage="base"),"test")
            self.assertEqual(measured["nominal"].shape,(6,64))
            path = directory/"step_000000000/nominal/episodes.json"
            episodes = json.loads(path.read_text())
            episodes[0]["seed"] = episodes[1]["seed"]
            path.write_text(json.dumps(episodes))
            with self.assertRaisesRegex(ValueError,"identities"):
                module.read_job(name,dict(stage="base"),"test")
            episodes[0]["seed"] = 162000
            episodes[0]["success30"] = False
            path.write_text(json.dumps(episodes))
            with self.assertRaisesRegex(ValueError,"Summary differs"):
                module.read_job(name,dict(stage="base"),"test")

    def test_checkpoint_provenance_is_required(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(module,"OUT",Path(tmp)):
            name,directory = self.fixture(Path(tmp))
            path = directory/"step_000000000/nominal/provenance.json"
            path.write_text(json.dumps(dict(checkpoint_sha256="wrong")))
            with self.assertRaisesRegex(ValueError,"provenance"):
                module.read_job(name,dict(stage="base"),"test")


if __name__ == "__main__":
    unittest.main()
