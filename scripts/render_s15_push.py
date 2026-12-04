"""Palm-view saved-state S15 clips with measured external-force arrows."""

import argparse
import json
from pathlib import Path

# Import the existing renderer first to retain its known software EGL setup.
from render_s14_push import endpoint
from force_vector_overlay import add_force_arrow, draw_projected_force
from inspect_orca_mesh_alignment import build_overlay
from s14_assets import model_assets
from summarize_s14_validation import digest
import mediapy
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def multi_endpoint(trace, episode):
    events = episode["planned_events"]
    if not events:
        raise ValueError("Missing planned disturbance events")
    if episode["clean_multi_event_success"]:
        last = events[-1]
        if any(not e["pulse_fully_applied"] or not e["sustained_to_next_event_or_end"]
               or e["recovery_delay_sec"] is None for e in events):
            raise ValueError("Successful label disagrees with event outcomes")
        end = last["start_sec"]+last["duration_sec"]+last["recovery_delay_sec"]+4.
        return min(799, int(round(end/.05))-1), "four_seconds_after_last_event_recovery"
    active, alive = trace["active"].astype(bool), trace["alive"].astype(bool)
    valid = (trace["hold"] > 0) & alive
    candidates = [(799, "full_horizon_failure")]
    terminal = np.flatnonzero(active & ~alive)
    dirty = np.flatnonzero(active & (trace["released"] > 0) &
        ((trace["substep_forbidden"] > 0) | (trace["substep_penetration"] > .003)))
    if len(terminal):
        candidates.append((int(terminal[0]), "episode_terminated"))
    if len(dirty):
        candidates.append((int(dirty[0]), "first_contact_quality_violation"))
    for index, event in enumerate(events):
        start = int(round(event["start_sec"]/.05))
        end = start+int(round(event["duration_sec"]/.05))
        stop = int(round(events[index+1]["start_sec"]/.05)) if index+1 < len(events) else 800
        if not event["eligible"]:
            candidates.append((start-1, "not_eligible_before_event"))
        elif event["recovery_delay_sec"] is None:
            candidates.append((min(799, end+99), "no_valid_window_by_deadline"))
        else:
            recovered = end+int(round(event["recovery_delay_sec"]/.05))
            invalid = np.flatnonzero(~valid[recovered:stop])
            if len(invalid):
                candidates.append((recovered+int(invalid[0]), "lost_valid_hold_before_next_event_or_end"))
    return min(candidates, key=lambda item:item[0])


def main():
    p = argparse.ArgumentParser()
    source_group = p.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--run", type=Path)
    source_group.add_argument("--schedule-evaluation", type=Path)
    p.add_argument("--step", type=int)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stills-only", action="store_true")
    args = p.parse_args()
    schedule = None
    if args.schedule_evaluation:
        if args.step is not None:
            p.error("A schedule evaluation identifies its checkpoint; omit --step")
        schedule = json.loads((args.schedule_evaluation/"config.json").read_text())
        result = json.loads((args.schedule_evaluation/"summary.json").read_text())
        if result["status"] != "completed":
            raise ValueError("Incomplete scheduled evaluation")
        args.run = Path(schedule["run"])
        checkpoint = Path(schedule["checkpoint"])
        args.step = int(checkpoint.parent.name.removeprefix("step_"))
        if (digest(checkpoint) != schedule["checkpoint_sha256"]
                or digest(args.run/"run_config.json") != schedule["input_config_sha256"]):
            raise ValueError("Changed scheduled-evaluation controller source")
    elif args.step is None:
        p.error("--run requires --step")
    config = json.loads((args.run/"run_config.json").read_text())
    summary = json.loads((args.run/"summary.json").read_text())
    if summary["status"] != "completed" or args.step > summary["final_step"]:
        raise ValueError("Require a completed measured checkpoint")
    step_dir = args.run/f"step_{args.step:09d}"
    trace_path = (args.schedule_evaluation/"trajectories.npz" if schedule else step_dir/"push960_preview.npz")
    episode_path = (args.schedule_evaluation/"episodes.json" if schedule else step_dir/"push960_episodes.json")
    episodes = json.loads(episode_path.read_text())
    with np.load(trace_path) as packet:
        if not 0 <= args.index < len(packet["qpos"]):
            raise ValueError("Requested episode has no saved trace")
        trace = {k:packet[k][args.index] for k in packet.files}
    episode = episodes[args.index]
    expected_seed = schedule["seeds"][args.index] if schedule else config["eval_start"]+args.index
    if len(trace["qpos"]) != 800 or episode["seed"] != expected_seed:
        raise ValueError("Episode/trace identity mismatch")
    for key in ("applied_force", "force_application_body", "input_time"):
        if key not in trace:
            raise ValueError("Missing measured force provenance: "+key)
    source = Path(config["model"])
    reference = Path(config["reference"])
    if (digest(source) != config["model_sha256"] or digest(reference) != config["reference_sha256"]
            or model_assets(source) != config["s15"]["model_assets_sha256"]):
        raise ValueError("Model, assets or reference changed")
    args.output.mkdir(parents=True, exist_ok=False)
    model, overlay = build_overlay(source, args.output/"render_only_overlay.xml")
    model.vis.global_.offwidth, model.vis.global_.offheight = 960, 720
    data = mujoco.MjData(model)
    palm = model.body("right_R-Carpals_8d1f1041").id
    tip = model.body("right_I-FingerTipAssembly_ec49c16c").id
    data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]] = 0
    mujoco.mj_forward(model, data)
    palm_axis = data.xmat[palm].reshape(3, 3).T @ (-data.xmat[tip].reshape(3, 3)[:, 0])
    data.qpos[:] = trace["qpos"][59]
    mujoco.mj_forward(model, data)
    offset = data.xmat[palm].reshape(3, 3) @ palm_axis + [0., 0., .15]
    offset /= np.linalg.norm(offset)
    camera = mujoco.MjvCamera()
    with np.load(reference) as packet:
        camera.lookat[:] = packet["object_position"]
    camera.distance = .36
    camera.azimuth = float(np.rad2deg(np.arctan2(-offset[1], -offset[0])))
    camera.elevation = min(float(-np.rad2deg(np.arcsin(offset[2]))), float(np.rad2deg(
        np.arcsin(min(.95, (camera.lookat[2]-.05)/camera.distance)))))
    end, reason = multi_endpoint(trace, episode) if schedule else endpoint(trace, episode)
    starts = [int(round(e["start_sec"]/.05)) for e in episode["planned_events"]] if schedule else [200]
    selected = sorted({0, end, *(min(max(0,s+offset),end) for s in starts for offset in (-2,0,3,4))})
    font = ImageFont.truetype("DejaVuSans.ttf", 16)
    videos, arrows, panels = [], [], []
    passed = episode["clean_multi_event_success"] if schedule else episode["clean_sustained_post_event_success"]
    label = "pass" if passed else "fail"
    condition = schedule["schedule"] if schedule else "push960"
    if not condition.isascii() or not all(c.isalnum() or c == "_" for c in condition):
        raise ValueError("Invalid filename condition label")
    with mujoco.Renderer(model, 720, 960) as renderer:
        for mode in ("visual", "collision"):
            option = mujoco.MjvOption()
            option.geomgroup[2], option.geomgroup[3] = mode == "visual", mode == "collision"
            filename = f"S15_cylinder_{condition}_{config['s15']['stage']}_{config['method']}_train{config['seed']}_step{args.step}_case{episode['seed']}_palm_{mode}_{label}.mp4"
            from contextlib import nullcontext
            context = nullcontext(None) if args.stills_only else mediapy.VideoWriter(
                str(args.output/filename), shape=(720, 960), fps=20)
            with context as writer:
                for i in selected if args.stills_only else range(end+1):
                    data.qpos[:], data.qvel[:], data.ctrl[:] = trace["qpos"][i], trace["qvel"][i], trace["ctrl"][i]
                    data.mocap_pos[:] = trace["mocap"][i]
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera, scene_option=option)
                    body = int(trace["force_application_body"][i])
                    if body != model.body("cube").id:
                        raise ValueError("Unexpected force body")
                    arrow = add_force_arrow(renderer.scene, data.xipos[body], trace["applied_force"][i])
                    picture = Image.fromarray(renderer.render())
                    projection = draw_projected_force(picture, renderer.scene, arrow)
                    if mode == "visual":
                        arrows.append(dict(frame=i, input_time_sec=float(trace["input_time"][i]),
                            projected_overlay=projection, **arrow))
                    draw = ImageDraw.Draw(picture)
                    draw.rectangle((0, 0, 960, 82), fill=(24, 26, 28))
                    draw.text((12, 5), f"S15 cylinder {condition} | {config['s15']['stage']} {config['method']} | step {args.step} | {mode}", font=font, fill="white")
                    force = trace["applied_force"][i]
                    draw.text((12, 30), f"t={(i+1)*.05:.2f}s | External F={np.linalg.norm(force):.2f} N | xyz=({force[0]:+.2f}, {force[1]:+.2f}, {force[2]:+.2f}) N", font=font, fill="white")
                    draw.text((12, 55), f"X-ray force overlay: 1 N = 1 cm in 3D | last 50 ms | strict hold={trace['hold'][i]:.2f}s", font=font, fill="white")
                    if i in selected:
                        picture.save(args.output/f"{mode}_step{i+1:04d}.png")
                        panels.append(picture.resize((320, 240)))
                    if writer:
                        writer.add_image(np.asarray(picture))
            if writer:
                videos.append(dict(file=filename, sha256=digest(args.output/filename)))
    sheet = Image.new("RGB", (320*len(selected), 480))
    for i, panel in enumerate(panels):
        sheet.paste(panel, ((i%len(selected))*320, (i//len(selected))*240))
    sheet.save(args.output/"contact_sheet.jpg")
    metadata = dict(run=str(args.run), checkpoint_step=args.step, episode=episode, videos=videos,
        condition=condition, schedule_evaluation=str(args.schedule_evaluation) if schedule else None,
        schedule_config_sha256=digest(args.schedule_evaluation/"config.json") if schedule else None,
        trace_sha256=digest(trace_path), input_config_sha256=digest(args.run/"run_config.json"),
        source_sha256=digest(Path(__file__)), vector_source_sha256=digest(Path(__file__).with_name("force_vector_overlay.py")),
        force_source="saved actual applied_force, world Newtons, body COM", arrow_scale_m_per_n=.01,
        force_interval="preceding control interval; COM at displayed end state", arrow_samples=arrows,
        stop_reason=reason, clip_last_time_sec=(end+1)*.05, full_evaluation_sec=40,
        overlay=overlay, limitation="Saved-state illustration, not an independent evaluation")
    (args.output/"render.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(args.output)


if __name__ == "__main__":
    main()
