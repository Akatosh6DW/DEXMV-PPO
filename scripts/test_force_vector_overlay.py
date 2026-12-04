import unittest
import mujoco
import numpy as np
from force_vector_overlay import add_force_arrow, project_world, draw_projected_force
from PIL import Image


class ForceVectorTests(unittest.TestCase):
    def setUp(self):
        self.model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
        self.scene = mujoco.MjvScene(self.model, maxgeom=8)

    def test_world_direction_and_fixed_scale(self):
        result = add_force_arrow(self.scene, [1, 2, 3], [0, -9.6, 0])
        np.testing.assert_allclose(result["end_world_m"], [1, 1.904, 3])
        self.assertEqual(self.scene.ngeom, 1)
        self.assertEqual(self.scene.geoms[0].type, mujoco.mjtGeom.mjGEOM_ARROW)
        self.assertAlmostEqual(float(self.scene.geoms[0].size[2])/2,.096,places=6)

    def test_zero_force_has_no_arrow(self):
        result = add_force_arrow(self.scene, [0, 0, 0], [0, 0, 0])
        self.assertEqual(self.scene.ngeom, 0)
        self.assertEqual(result["magnitude_n"], 0)

    def test_double_force_double_length(self):
        a = add_force_arrow(self.scene, [0, 0, 0], [1, 2, 3])
        b = add_force_arrow(self.scene, [0, 0, 0], [2, 4, 6])
        np.testing.assert_allclose(np.asarray(a["end_world_m"])*2, b["end_world_m"])

    def test_nonfinite_or_invalid_scale_is_rejected(self):
        for force, scale in (([float("nan"), 0, 0], .01), ([1, 0, 0], 0)):
            with self.assertRaises(ValueError):
                add_force_arrow(self.scene, [0, 0, 0], force, scale)

    def camera(self):
        cam = mujoco.MjvGLCamera()
        cam.forward[:], cam.up[:] = [0,0,-1], [0,1,0]
        cam.frustum_near, cam.frustum_far = 1,100
        cam.frustum_bottom, cam.frustum_top = -1,1
        return cam

    def test_projection_axes_and_perspective(self):
        cam = self.camera()
        np.testing.assert_allclose(project_world(cam,[0,0,-2],200,100),[100,50])
        np.testing.assert_allclose(project_world(cam,[2,0,-2],200,100),[150,50])
        np.testing.assert_allclose(project_world(cam,[4,0,-4],200,100),[150,50])
        np.testing.assert_allclose(project_world(cam,[0,1,-2],200,100),[100,25])
        self.assertIsNone(project_world(cam,[0,0,1],200,100))

    def test_orthographic_and_offaxis(self):
        cam = self.camera()
        cam.orthographic = 1
        cam.frustum_center = .5
        np.testing.assert_allclose(project_world(cam,[.5,0,-2],200,100),[100,50])
        np.testing.assert_allclose(project_world(cam,[.5,0,-8],200,100),[100,50])

    def test_explicit_horizontal_frustum(self):
        cam = self.camera()
        cam.frustum_width = .5
        np.testing.assert_allclose(project_world(cam,[.5,0,-2],200,100),[150,50])

    def test_zero_force_leaves_pixels_unchanged(self):
        picture = Image.new("RGB", (200,100))
        original = np.array(picture)
        result = draw_projected_force(picture, self.scene,
            add_force_arrow(self.scene,[0,0,-2],[0,0,0]))
        self.assertFalse(result["visible"])
        np.testing.assert_array_equal(picture, original)


if __name__ == "__main__":
    unittest.main()
