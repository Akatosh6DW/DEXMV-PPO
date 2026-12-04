import unittest
import numpy as np
from analyze_s15_acquisition import acquisition_rows


class AcquisitionTests(unittest.TestCase):
    def test_masks_inactive_and_late_frames(self):
        z = np.zeros((1, 4))
        trace = {key:z.copy() for key in ("contacts", "thumb", "pad_pair", "substep_force_peak",
                 "substep_penetration", "cube_z", "spawn_z")}
        trace.update(active=np.array([[1, 1, 0, 1]]), input_time=np.array([[0., 1., 1.5, 2.]]),
                     pad_audit=np.ones((1, 4, 6)))
        trace["contacts"][:] = 2
        trace["thumb"][:] = [[1, 0, 1, 1]]
        trace["substep_force_peak"][:] = [[2, 3, 999, 999]]
        row = acquisition_rows(trace, [161000])[0]
        self.assertEqual(row["observed_steps"], 2)
        self.assertEqual(row["broad_pair_fraction"], .5)
        self.assertEqual(row["peak_force_n"], 3)
        self.assertEqual(row["mean_pad_potential"], 1)


if __name__ == "__main__":
    unittest.main()
