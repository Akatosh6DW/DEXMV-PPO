"""Render saved S14 push trajectories; short clips never replace full evaluation."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/50_mesa.json")
os.environ.setdefault("LP_NUM_THREADS", "2")

import mediapy
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from inspect_orca_mesh_alignment import build_overlay
from summarize_s14_validation import digest


def endpoint(trace, episode):
    if episode["clean_sustained_post_event_success"]:
        return min(799, int(round((10.2+episode["recovery_delay_sec"]+4)/.05))-1), "four_seconds_after_event_window_start"
    candidates = [(799, "full_horizon_failure")]
    terminal = np.flatnonzero(trace["active"].astype(bool) & ~trace["alive"].astype(bool))
    if len(terminal):
        candidates.append((int(terminal[0]), "episode_terminated"))
    released = (trace["released"] > 0) & trace["active"].astype(bool)
    dirty = np.flatnonzero(released & ((trace["substep_forbidden"] > 0) | (trace["substep_penetration"] > .003)))
    if len(dirty):
        candidates.append((int(dirty[0]), "first_contact_quality_violation"))
    if not episode["pre_event_valid"]:
        candidates.append((199, "not_eligible_before_push"))
    elif episode["recovery_delay_sec"] is None:
        candidates.append((303, "no_valid_window_by_deadline"))
    else:
        start = 204+int(round(episode["recovery_delay_sec"]/.05))
        invalid = np.flatnonzero(~((trace["hold"][start:] > 0) & trace["alive"][start:].astype(bool)))
        if len(invalid):
            candidates.append((start+int(invalid[0]), "lost_valid_hold_after_first_window"))
    return min(candidates, key=lambda item:item[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--evaluation", type=Path, required=True)
    p.add_argument("--label", required=True, help="Short ASCII controller label for filenames/captions")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stills-only", action="store_true")
    args = p.parse_args()
    if not args.label.isascii() or not all(c.isalnum() or c in "_-" for c in args.label):
        p.error("Use an ASCII alphanumeric label with optional underscore/hyphen")
    config = json.loads((args.evaluation/"config.json").read_text())
    if json.loads((args.evaluation/"summary.json").read_text())["status"] != "completed":
        raise ValueError("Require a completed full evaluation")
    episodes = json.loads((args.evaluation/"push960_episodes.json").read_text())
    trace_path = args.evaluation/"push960_preview.npz"
    with np.load(trace_path) as archive:
        if not 0 <= args.index < len(archive["qpos"]):
            raise ValueError("The requested case has no saved preview")
        trace = {k:archive[k][args.index] for k in archive.files}
    episode = episodes[args.index]
    if episode["seed"] != config["seeds"][args.index] or len(trace["qpos"]) != 800:
        raise ValueError("Trace/episode identity mismatch")
    source = Path(config["model"])
    if digest(source) != config["model_sha256"] or digest(Path(config["reference"])) != config["reference_sha256"]:
        raise ValueError("Input model/reference changed")
    args.output.mkdir(parents=True, exist_ok=False)
    model, overlay = build_overlay(source, args.output/"render_only_overlay.xml")
    model.vis.global_.offwidth, model.vis.global_.offheight = 960, 720
    data = mujoco.MjData(model)
    palm = model.body("right_R-Carpals_8d1f1041").id
    index = model.body("right_I-FingerTipAssembly_ec49c16c").id
    data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]] = 0
    mujoco.mj_forward(model, data)
    palm_axis = data.xmat[palm].reshape(3, 3).T @ (-data.xmat[index].reshape(3, 3)[:, 0])
    data.qpos[:] = trace["qpos"][59]
    mujoco.mj_forward(model, data)
    offset = data.xmat[palm].reshape(3, 3) @ palm_axis + np.array([0., 0., .15])
    offset /= np.linalg.norm(offset)
    camera = mujoco.MjvCamera()
    with np.load(config["reference"]) as reference:
        camera.lookat[:] = reference["object_position"]
    camera.distance = .36
    camera.azimuth = float(np.rad2deg(np.arctan2(-offset[1], -offset[0])))
    camera.elevation = float(-np.rad2deg(np.arcsin(offset[2])))
    camera.elevation = min(camera.elevation, float(np.rad2deg(np.arcsin(
        min(.95, (camera.lookat[2]-.05)/camera.distance)))))
    end, reason = endpoint(trace, episode)
    selected = sorted({0, min(59, end), min(198, end), min(202, end), min(205, end), end})
    font = ImageFont.truetype("DejaVuSans.ttf", 17)
    panels, videos = [], []
    with mujoco.Renderer(model, 720, 960) as renderer:
        for mode in ("visual", "collision"):
            option = mujoco.MjvOption()
            option.geomgroup[2], option.geomgroup[3] = mode == "visual", mode == "collision"
            label = "sustained_pass" if episode["clean_sustained_post_event_success"] else "fail"
            filename = f"S14_cylinder_push960_{args.label}_seed{episode['seed']}_palm_{mode}_{label}.mp4"
            context = nullcontext(None) if args.stills_only else mediapy.VideoWriter(
                str(args.output/filename), shape=(720, 960), fps=20)
            with context as writer:
                for i in selected if args.stills_only else range(end+1):
                    data.qpos[:], data.qvel[:], data.ctrl[:] = trace["qpos"][i], trace["qvel"][i], trace["ctrl"][i]
                    data.mocap_pos[:] = trace["mocap"][i]
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera, scene_option=option)
                    picture = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(picture)
                    draw.rectangle((0, 0, 960, 60), fill=(24, 26, 28))
                    draw.text((12, 6), f"S14 cylinder | {args.label} | seed {episode['seed']} | {mode}", font=font, fill="white")
                    push = "PUSH ACTIVE" if 200 <= i < 204 else "push: 10.0-10.2 s"
                    draw.text((12, 33), f"t={(i+1)*.05:.2f}s | {push} | strict hold={trace['hold'][i]:.2f}s", font=font, fill="white")
                    if i in selected:
                        picture.save(args.output/f"{mode}_step{i+1:04d}.png")
                        panels.append(picture.resize((320, 240)))
                    if writer:
                        writer.add_image(np.asarray(picture))
            if writer:
                videos.append(dict(file=filename, sha256=digest(args.output/filename)))
    sheet = Image.new("RGB", (320*len(selected), 480))
    for i, panel in enumerate(panels):
        sheet.paste(panel, ((i % len(selected))*320, (i//len(selected))*240))
    sheet.save(args.output/"contact_sheet.jpg")
    report = dict(evaluation=str(args.evaluation), episode=episode, first_state_time_sec=.05,
        clip_last_state_time_sec=(end+1)*.05, stop_reason=reason, videos=videos,
        full_evaluation_duration_sec=40, trace_sha256=digest(trace_path),
        evaluation_config_sha256=digest(args.evaluation/"config.json"),
        renderer_source_sha256=digest(Path(__file__)), overlay=overlay,
        camera=dict(azimuth=camera.azimuth, elevation=camera.elevation, distance=camera.distance,
                    lookat=camera.lookat.tolist()),
        limitation="Saved-state rendering, not new simulation; short clip does not establish 40-second success.")
    (args.output/"render.json").write_text(json.dumps(report, indent=2)+"\n")
    (args.output/"README.md").write_text("# S14 Cylinder Push Preview\n\n"
        f"Controller: {args.label}. Initial seed: {episode['seed']}. Palm view, visual and collision modes.\n\n"
        f"Full 40-second sustained-event result: {episode['clean_sustained_post_event_success']}. "
        f"Original continuous-30-second result: {episode['success30']}.\n\n"
        f"Displayed states: 0.05 to {(end+1)*.05:.2f} seconds. Stop reason: {reason}. "
        "The clip is illustrative; performance comes from complete paired episode statistics.\n")
    print(args.output)


if __name__ == "__main__":
    main()
