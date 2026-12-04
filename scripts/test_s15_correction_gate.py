import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from audit_s15_correction_gate import inspect


class GateAuditTests(unittest.TestCase):
    def fixture(self, tmp, illegal=False):
        run = Path(tmp)/"adapt"
        folder = run/"step_000000000"
        folder.mkdir(parents=True)
        (run/"run_config.json").write_text(json.dumps(dict(s15=dict(stage="adapt"),eval_start=161000)))
        (folder/"push960_episodes.json").write_text('[{"seed":161000,"pre_event_valid":false}]')
        time = np.arange(800)[None,:]*.05
        correction = np.zeros((1,800,17))
        if illegal:
            correction[0,100,0] = .01
        np.savez(folder/"push960_preview.npz",active=np.ones((1,800),bool),
            alive=np.ones((1,800),bool),hold=np.zeros((1,800)),input_time=time,
            motion_latch=(time>=10.05).astype(float),applied_force=np.zeros((1,800,3)),
            correction_requested=correction,correction_realized=correction)
        return run

    def test_closed_gate_cannot_correct_pre_event_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows,_ = inspect(self.fixture(tmp),0)
            self.assertTrue(rows[0]["cannot_correct_observed_pre_event_failure"])
            self.assertEqual(rows[0]["gate_open_fraction_3_to_10"],0)
            self.assertAlmostEqual(rows[0]["first_nonzero_gate_input_sec"],10.05)

    def test_reject_inconsistent_closed_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,"closed gate"):
                inspect(self.fixture(tmp,illegal=True),0)


if __name__ == "__main__":
    unittest.main()
