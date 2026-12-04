"""Check timestep-only XML transfer without running a performance experiment."""

from pathlib import Path
import tempfile
import unittest

import mujoco

from probe_s14_composite_timestep import half_step_model


class CompositeTimestepTests(unittest.TestCase):
    def test_only_timestep_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root/"original.xml", root/"half.xml"
            source.write_text('<mujoco><option timestep=".001" noslip_iterations="3" impratio="4"/>'
                '<worldbody><geom type="sphere" size=".03" friction="1.35 .025 .004"/></worldbody></mujoco>')
            original = source.read_bytes()
            fields = half_step_model(source, target)
            self.assertEqual(source.read_bytes(), original)
            model = mujoco.MjModel.from_xml_path(str(target))
            self.assertEqual(model.opt.timestep, .0005)
            self.assertEqual(model.opt.noslip_iterations, 3)
            self.assertEqual(model.opt.impratio, 4)
            self.assertIn("actuator_ctrlrange", fields)
            self.assertIn("body_inertia", fields)

    def test_rejects_unregistered_starting_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for dt, iterations in ((".005", 3), (".001", 0)):
                source, target = root/"original.xml", root/"half.xml"
                source.write_text(f'<mujoco><option timestep="{dt}" noslip_iterations="{iterations}"/>'
                    '<worldbody><geom type="sphere" size=".03"/></worldbody></mujoco>')
                with self.assertRaises(ValueError):
                    half_step_model(source, target)
                self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
