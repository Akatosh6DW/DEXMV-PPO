"""Check projection against actual MuJoCo segmentation pixels, not just algebra."""

import os
os.environ.setdefault("MUJOCO_GL","egl")
os.environ.setdefault("PYOPENGL_PLATFORM","egl")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE","1")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES","/usr/share/glvnd/egl_vendor.d/50_mesa.json")
os.environ.setdefault("LP_NUM_THREADS","2")

import unittest
import mujoco
import numpy as np

from force_vector_overlay import add_force_arrow, project_world


class RenderProjectionTests(unittest.TestCase):
    def test_native_arrow_tip_matches_world_endpoint(self):
        model = mujoco.MjModel.from_xml_string('<mujoco><visual><global offwidth="960" offheight="720"/></visual><worldbody/></mujoco>')
        data = mujoco.MjData(model)
        camera = mujoco.MjvCamera()
        camera.distance,camera.azimuth,camera.elevation = .36,90,-90
        camera.lookat[:] = 0
        with mujoco.Renderer(model,720,960) as renderer:
            renderer.update_scene(data,camera)
            arrow = add_force_arrow(renderer.scene,[0,0,0],[9.6,0,0])
            geom = renderer.scene.geoms[renderer.scene.ngeom-1]
            geom.segid,geom.objid,geom.objtype = 0,123,mujoco.mjtObj.mjOBJ_GEOM
            renderer.enable_segmentation_rendering()
            pixels = renderer.render()
            y,x = np.where(pixels[...,0] == 123)
            self.assertGreater(len(x),10)
            glcam = mujoco.mjv_averageCamera(renderer.scene.camera[0],renderer.scene.camera[1])
            start,end = [project_world(glcam,arrow[k],960,720) for k in ("origin_world_m","end_world_m")]
            direction = (end-start)/np.linalg.norm(end-start)
            extent = ((np.stack((x+.5,y+.5),axis=1)-start)@direction).max()
            # The narrow cone tip between pixel rows can lose ~3 pixels;
            # four pixels still readily rejects the previous half-length mesh.
            self.assertAlmostEqual(extent,np.linalg.norm(end-start),delta=4.)

    def test_projected_points_match_rendered_centroids(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco>
          <visual><global offwidth="960" offheight="720"/></visual>
          <worldbody>
            <geom name="a" type="sphere" size=".002" pos="0 0 0"/>
            <geom name="b" type="sphere" size=".002" pos=".0822 .0496 0"/>
            <geom name="c" type="sphere" size=".002" pos="-.03 .02 .03"/>
          </worldbody></mujoco>''')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model,data)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0,0,0]
        camera.distance = .36
        camera.azimuth,camera.elevation = 105,-50
        with mujoco.Renderer(model,720,960) as renderer:
            renderer.update_scene(data,camera)
            renderer.enable_segmentation_rendering()
            for custom_width in (False,True):
                if custom_width:
                    for cam in renderer.scene.camera:
                        cam.frustum_width = .4*(cam.frustum_top-cam.frustum_bottom)*960/720
                pixels = renderer.render()
                glcam = mujoco.mjv_averageCamera(renderer.scene.camera[0],renderer.scene.camera[1])
                for name in ("a","b","c"):
                    gid = model.geom(name).id
                    mask = (pixels[...,0] == gid) & (pixels[...,1] == mujoco.mjtObj.mjOBJ_GEOM)
                    y,x = np.where(mask)
                    self.assertGreater(len(x),10)
                    observed = np.array([x.mean()+.5,y.mean()+.5])
                    projected = project_world(glcam,data.geom_xpos[gid],960,720)
                    np.testing.assert_allclose(projected,observed,atol=1.,rtol=0)


if __name__ == "__main__":
    unittest.main()
