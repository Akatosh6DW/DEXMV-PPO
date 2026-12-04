"""Find cylinder pregrasps from contact geometry and verify them in MuJoCo."""

import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.optimize import least_squares

from diagnose_orca_grasp import model_indices
from orca_s06_env import PAD_NAMES, cylinder_contacts
from s13_runtime import digest, write_csv, write_json


def fit_pregrasp(model, position, quaternion, initial, azimuth, thumb_height):
    qids, object_qid, _ = model_indices(model)
    pads = np.array([model.geom(name).id for name in PAD_NAMES])
    bodies = model.geom_bodyid[pads]
    geoms = np.flatnonzero(model.geom_contype == 1)
    cube = model.geom("cube").id
    data = mujoco.MjData(model)
    data.qpos[object_qid:object_qid + 7] = np.r_[position, quaternion]
    data.mocap_pos[0] = [0., 0., -1.]
    mujoco.mj_kinematics(model, data)
    rotation = data.geom_xmat[cube].reshape(3, 3).copy()
    theta = np.deg2rad(azimuth)
    outward = np.column_stack((np.cos(theta), np.sin(theta), np.zeros(3))) @ rotation.T
    radii = model.geom_size[pads, 0]
    targets = position + (model.geom_size[cube, 0] + radii - .0002)[:, None] * outward
    targets[0] += thumb_height * rotation[:, 2]
    chosen = np.r_[0, np.arange(7, 17)]
    low, high = model.actuator_ctrlrange[chosen].T
    q = initial.copy()

    def residual(angles):
        q[chosen] = angles
        data.qpos[qids] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        depths = np.zeros(model.ngeom)
        for contact in data.contact[:data.ncon]:
            if cube in contact.geom:
                geom = contact.geom2 if contact.geom1 == cube else contact.geom1
                depths[geom] = max(depths[geom], -contact.dist)
        depths[pads] = np.maximum(depths[pads] - .0005, 0.)
        facing = -data.xmat[bodies].reshape(3, 3, 3)[:, :, 0]
        return np.r_[(data.geom_xpos[pads] - targets).ravel(),
                     .008 * (facing + outward).ravel(), 6 * depths[geoms],
                     .0005 * (angles - initial[chosen])]

    result = least_squares(residual, np.clip(initial[chosen], low + 1e-7, high - 1e-7),
                           bounds=(low, high), max_nfev=250)
    error = residual(result.x)
    return q.copy(), dict(azimuth_deg=list(azimuth), thumb_height_m=thumb_height,
        fit_cost_m=float(np.linalg.norm(error)),
        pad_position_error_m=np.linalg.norm(error[:9].reshape(3, 3), axis=1).tolist(),
        nfev=result.nfev, ctrl=q.tolist())


def check_grasp(env, position, quaternion, angles, control, duration):
    model = env.mj_model
    data = mujoco.MjData(model)
    qids, object_qid, _ = model_indices(model)
    data.qpos[qids] = angles
    data.qpos[object_qid:object_qid + 7] = np.r_[position, quaternion]
    data.ctrl[:] = control
    support = position - [0., 0., env.half_height + .004]
    data.mocap_pos[0] = support
    mujoco.mj_forward(model, data)
    env.native.audit[:] = 0.
    env.native.sample_contacts(data)
    initial_depth = float(env.native.audit[0])
    initial_forbidden = bool(env.native.audit[1])
    hold, best, peak, depth = 0., 0., 0., initial_depth
    forbidden = False
    while data.time < duration:
        data.mocap_pos[0] = support - [0., 0., np.clip((data.time - 2.) * .2, 0., .2)]
        mujoco.mj_step(model, data)
        env.native.audit[:] = 0.
        env.native.pad_audit[:] = [1., 1., 0., 0., 0., 0.]
        env.native.sample_contacts(data)
        step_depth, step_forbidden, step_peak = env.native.audit
        peak = max(peak, float(step_peak))
        depth = max(depth, float(step_depth))
        if data.time >= 3.:
            forbidden |= bool(step_forbidden)
            stable = (np.all(env.native.pad_audit[:2] > 0) and not np.any(env.native.pad_audit[2:4])
                      and not step_forbidden and step_depth <= .003
                      and data.qpos[object_qid + 2] > position[2] - .01)
            hold = hold + model.opt.timestep if stable else 0.
            best = max(best, hold)
        if data.qpos[object_qid + 2] < position[2] - .055:
            break
    good, bad, _ = cylinder_contacts(model, data)
    return dict(initial_depth_m=initial_depth, initial_forbidden=initial_forbidden,
                best_strict_hold_sec=best, final_strict_hold_sec=hold,
                forbidden_after_release=forbidden, max_depth_m=depth, peak_force_n=peak,
                final_height_m=float(data.qpos[object_qid + 2]), final_good_load_n=good.tolist(),
                final_bad_load_n=bad.tolist(), simulated_sec=float(data.time))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thumb-height-mm", type=float, default=0.)
    args = parser.parse_args()
    if not np.isfinite(args.thumb_height_mm) or abs(args.thumb_height_mm) > 15:
        parser.error("Keep the thumb center on the cylinder side wall")
    started = time.monotonic()
    from s15_controllers import make_env

    model_path, task_packet = args.input/"model.xml", args.input/"reference.npz"
    env = make_env("S07", model_path, "pure", task_packet)
    # Use the same fixed task geometry as F01. The motion frames and reference
    # endpoint never enter this fit or native feasibility probe.
    position, quaternion = np.asarray(env._spawn_pos), np.asarray(env.object_quaternion)
    initial = np.asarray(env._config.initial_ctrl, dtype=float)
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(model_sha256=digest(model_path), task_packet_sha256=digest(task_packet),
        source_sha256=digest(Path(__file__)), motion_reference_used=False, policy_updates=0,
        support_withdrawal_sec=[2., 3.], probe_seconds=5.,
        thumb_height_m=args.thumb_height_mm / 1000,
        azimuth_triplets_deg=[[155, -53, -9], [165, -58, -13], [145, -68, -17]],
        flexion_preloads_rad=[0., .035, .07], jitter_offsets_m=[[0., 0.], [.0015, -.0015], [-.0015, .0015]])
    write_json(args.output/"config.json", config)
    rows, fits = [], []
    for triplet in config["azimuth_triplets_deg"]:
        q, fit = fit_pregrasp(env.mj_model, position, quaternion, initial, triplet, config["thumb_height_m"])
        fits.append(fit)
        for preload in config["flexion_preloads_rad"]:
            ctrl = q.copy()
            ctrl[[8, 9, 11, 12, 15, 16]] += preload
            ctrl = np.clip(ctrl, *env.mj_model.actuator_ctrlrange.T)
            for dx, dy in config["jitter_offsets_m"]:
                observed = check_grasp(env, position + [dx, dy, 0.], quaternion, q, ctrl, 5.)
                rows.append(dict(fit=len(fits) - 1, preload_rad=preload, dx_m=dx, dy_m=dy, **observed))
        write_csv(args.output/"metrics.csv", rows)
        print(json.dumps(dict(fit=fit, best_strict_hold_sec=max(r["best_strict_hold_sec"] for r in rows))), flush=True)
    write_json(args.output/"summary.json", dict(status="completed", fits=fits, rows=rows,
        physics_substeps=sum(round(r["simulated_sec"]/env.mj_model.opt.timestep) for r in rows),
        elapsed_sec=time.monotonic() - started))


if __name__ == "__main__":
    main()
