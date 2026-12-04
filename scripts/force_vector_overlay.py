"""Render-only world-space force vectors; never mutate simulation forces."""

import mujoco
import numpy as np


def project_world(camera, point, width, height):
    """MuJoCo mono frustum projection, with top-left image coordinates.

    Match MuJoCo's OpenGL projection, including an explicitly supplied
    horizontal half-width. Zero requests the viewport-derived aspect ratio.
    """
    forward = np.asarray(camera.forward, float)
    up = np.asarray(camera.up, float)
    point = np.asarray(point, float)
    span = float(camera.frustum_top-camera.frustum_bottom)
    halfwidth = float(camera.frustum_width)
    if halfwidth == 0 and height > 0:
        halfwidth = .5*span*width/height
    if (width <= 0 or height <= 0 or span <= 0 or camera.frustum_near <= 0
            or not np.isfinite(halfwidth) or halfwidth <= 0
            or point.shape != (3,) or not np.isfinite(point).all()
            or np.linalg.norm(forward) == 0 or np.linalg.norm(up) == 0):
        raise ValueError("Invalid camera projection")
    forward = forward/np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) == 0:
        raise ValueError("Degenerate camera basis")
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    delta = point-np.asarray(camera.pos, float)
    depth = float(delta@forward)
    if depth < camera.frustum_near:
        return None
    scale = 1. if camera.orthographic else camera.frustum_near/depth
    x, y = scale*float(delta@right), scale*float(delta@up)
    return np.array([width*(.5+(x-camera.frustum_center)/(2*halfwidth)),
                     height*(camera.frustum_top-y)/span])


def draw_projected_force(picture, scene, arrow):
    """X-ray annotation of the SAME endpoints, so object occlusion cannot hide it."""
    if arrow["magnitude_n"] == 0:
        return dict(visible=False)
    if scene.enabletransform or int(scene.stereo) != 0:
        raise ValueError("Projected overlay requires the untransformed mono scene")
    camera = mujoco.mjv_averageCamera(scene.camera[0], scene.camera[1])
    a, b = [project_world(camera, arrow[key], *picture.size)
            for key in ("origin_world_m", "end_world_m")]
    if a is None or b is None:
        return dict(visible=False, reason="endpoint_behind_near_plane")
    from PIL import ImageDraw
    draw = ImageDraw.Draw(picture)
    length = float(np.linalg.norm(b-a))
    if length >= 1.:
        direction = (b-a)/length
        perpendicular = np.array([-direction[1], direction[0]])
        head = min(12., length*.35)
        points = [tuple(b), tuple(b-head*direction+head*.45*perpendicular),
                  tuple(b-head*direction-head*.45*perpendicular)]
        draw.line([tuple(a), tuple(b)], fill="white", width=7)
        draw.line([tuple(a), tuple(b)], fill=(235,35,40), width=3)
        draw.polygon(points, fill=(235,35,40), outline="white")
    draw.ellipse((a[0]-4,a[1]-4,a[0]+4,a[1]+4), fill=(235,35,40), outline="white", width=2)
    return dict(visible=True, origin_pixel=a.tolist(), end_pixel=b.tolist(),
        projection_length_pixel=length, depth_tested=False,
        meaning="Same world-force endpoints; visible-through-object annotation")


def add_force_arrow(scene, point, force, meters_per_newton=.01):
    point, force = np.asarray(point, float), np.asarray(force, float)
    if (point.shape != (3,) or force.shape != (3,) or not np.isfinite(point).all()
            or not np.isfinite(force).all() or not np.isfinite(meters_per_newton)
            or meters_per_newton <= 0):
        raise ValueError("Require finite world point/force and a positive fixed scale")
    end = point + meters_per_newton*force
    if np.linalg.norm(force) > 0:
        if scene.ngeom >= scene.maxgeom:
            raise ValueError("No render-only geometry slot for external force")
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), point,
            np.eye(3).reshape(-1), np.array([1., .12, .05, 1.], np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, .003, point, end)
        # MuJoCo 3.5's single-headed mesh reaches size[2]/2, unlike a line.
        # Compensate only the render geometry; force/endpoints stay unchanged.
        geom.size[2] *= 2
        geom.emission = .8
        scene.ngeom += 1
    return dict(origin_world_m=point.tolist(), end_world_m=end.tolist(),
        force_world_n=force.tolist(), magnitude_n=float(np.linalg.norm(force)),
        meters_per_newton=float(meters_per_newton), native_arrow_axial_scale=2.)
