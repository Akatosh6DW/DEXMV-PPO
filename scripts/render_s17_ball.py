"""Render a recorded hard or elastic sphere trajectory using the Orca CAD."""

from argparse import ArgumentParser
import json
from pathlib import Path
import tempfile

import mediapy
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from inspect_orca_mesh_alignment import build_overlay
from force_vector_overlay import add_force_arrow, draw_projected_force
from s17_ball import CENTER, DT


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("step", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--collision", action="store_true")
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--force-overlay", action="store_true")
    args = parser.parse_args()
    size = (560, 720)
    with tempfile.TemporaryDirectory() as directory:
        model, _ = build_overlay(args.run/"model.xml", Path(directory)/"visual.xml")
        model.vis.global_.offheight, model.vis.global_.offwidth = size
        data = mujoco.MjData(model)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = CENTER+[0., 0., .055]
        camera.azimuth, camera.elevation, camera.distance = 160., -9., .44
        option = mujoco.MjvOption()
        option.geomgroup[:] = 0
        option.geomgroup[[0, 1, 3 if args.collision else 2]] = 1
        option.flexgroup[:] = 1
        option.flags[mujoco.mjtVisFlag.mjVIS_FLEXFACE] = True
        option.flags[mujoco.mjtVisFlag.mjVIS_FLEXSKIN] = False
        option.flags[mujoco.mjtVisFlag.mjVIS_FLEXEDGE] = args.collision
        if not args.collision:
            for name in ("ball_geom", "s17_tray_geom"):
                geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
                if geom >= 0:
                    model.geom_group[geom] = 2
        source = args.trace or args.run/f"step_{args.step:09d}"/"trajectory.npz"
        arrows = []
        with (np.load(source) as trace,
              mujoco.Renderer(model, height=size[0], width=size[1]) as renderer,
              mediapy.VideoWriter(str(args.output), shape=size, fps=round(1/DT)) as writer):
            material = "elastic sphere" if model.nflex else "rigid sphere"
            for i, time in enumerate(trace["time"]):
                data.time = time
                data.qpos[:] = trace["qpos"][i]
                data.qvel[:] = trace["qvel"][i]
                data.ctrl[:] = trace["ctrl"][i]
                data.mocap_pos[:] = trace["mocap_pos"][i]
                data.mocap_quat[:] = trace["mocap_quat"][i]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera, scene_option=option)
                arrow = None
                if args.force_overlay:
                    force = trace["impulse_ns"][i]/DT
                    if np.linalg.norm(force)>0:
                        arrow = add_force_arrow(renderer.scene, trace["center"][i], force)
                frame = Image.fromarray(renderer.render())
                if arrow:
                    projection = draw_projected_force(frame, renderer.scene, arrow)
                    arrows.append(dict(frame=i, display_time_sec=float(time), projection=projection, **arrow))
                text = (f"Orca   {material}   t = {time:.2f} s\n"
                        f"Tray force {trace['tray_force_n'][i]:.2f} N   "
                        f"Clean hold {trace['hold_sec'][i]:.2f} s   "
                        f"Strain {100*trace['strain'][i]:.1f}%")
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, size[1], 43), fill=(22, 24, 30))
                draw.text((10, 6), text, fill="white")
                if arrow:
                    draw.text((475, 15), f"External force {arrow['magnitude_n']:.2f} N", fill="white")
                writer.add_image(np.asarray(frame))
        if args.force_overlay:
            args.output.with_suffix(".json").write_text(json.dumps(dict(
                trace=str(source), force_source="center and actual interval impulse divided by .05 s",
                arrow_metres_per_newton=.01, samples=arrows), indent=2)+"\n")


if __name__ == "__main__":
    main()
