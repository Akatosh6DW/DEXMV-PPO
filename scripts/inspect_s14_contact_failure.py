"""Reconstruct contact geometry from saved states, without inventing substep loads."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np


def inspect(path, seed=None):
    config = json.loads((path/"config.json").read_text())
    if json.loads((path/"summary.json").read_text())["status"] != "completed":
        raise ValueError("Incomplete evaluation")
    if config["conditions"] != ["friction60"]:
        raise ValueError("This diagnostic expects a low-friction evaluation")
    if seed is None:
        if len(config["seeds"]) != 1:
            raise ValueError("Explicitly select --seed for a batched diagnostic")
        seed = config["seeds"][0]
    index = config["seeds"].index(seed)
    model_path = Path(config["model"])
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != config["model_sha256"]:
        raise ValueError("Model changed")
    model = mujoco.MjModel.from_xml_path(str(model_path))
    model.geom_friction[model.geom_contype != 0, 0] *= .6
    data = mujoco.MjData(model)
    cube = model.geom("cube").id
    with np.load(path/"friction60_preview.npz") as archive:
        if index >= len(archive["qpos"]):
            raise ValueError("Selected case is not in the saved preview; do not substitute another case")
        trace = {k:archive[k][index] for k in archive.files}
    snapshots = []
    for sec in (3., 3.05, 4., 10., 20., 40.):
        i = int(round(sec/.05))-1
        data.qpos[:] = trace["qpos"][i]
        data.qvel[:] = trace["qvel"][i]
        data.ctrl[:] = trace["ctrl"][i]
        data.mocap_pos[:] = trace["mocap"][i]
        mujoco.mj_forward(model, data)
        contacts = []
        for c in data.contact[:data.ncon]:
            if cube not in c.geom or c.dist > 0:
                continue
            gid = int(c.geom2 if c.geom1 == cube else c.geom1)
            name = model.geom(gid).name or ""
            finger = next((f for f in ("thumb", "index", "middle") if name.startswith(f"orca_{f}_")), None)
            if finger is None:
                continue
            bid = model.geom_bodyid[gid]
            rotation = data.xmat[bid].reshape(3, 3)
            point = (c.pos-data.xpos[bid]) @ rotation
            normal = (c.frame[:3]*(1 if c.geom1 == gid else -1)) @ rotation
            distal_margin = point[2]-(.015 if finger == "thumb" else .024)
            facing_margin, side_margin = -normal[0]-.7, .5-abs(normal[1])
            contacts.append(dict(finger=finger, geom=name, penetration_mm=float(-1000*c.dist),
                local_point_m=point.tolist(), local_normal=normal.tolist(),
                distal_margin_mm=float(1000*distal_margin), facing_margin=float(facing_margin),
                side_margin=float(side_margin),
                geometry_qualifies=bool(name.startswith(f"orca_{finger}_tip_") and
                    distal_margin >= 0 and facing_margin >= 0 and side_margin >= 0)))
        snapshots.append(dict(time_sec=sec, original_pad_audit=trace["pad_audit"][i].tolist(),
            original_strict_hold_sec=float(trace["hold"][i]), contacts=contacts))
    episodes = json.loads((path/"friction60_episodes.json").read_text())
    return dict(evaluation=str(path), seed=seed, checkpoint_sha256=config["checkpoint_sha256"],
        episode=next(row for row in episodes if row["seed"] == seed), snapshots=snapshots,
        trace_sha256=hashlib.sha256((path/"friction60_preview.npz").read_bytes()).hexdigest())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--evaluations", type=Path, nargs="+", required=True)
    p.add_argument("--seed", type=int, help="Explicit selected case; must be present in saved previews")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = dict(scope="Selected development failure; not performance statistics. "
        "Original pad_audit records substep load tests. Reconstructed geometry at saved control "
        "boundaries does not reconstruct solver warm-start, contact forces, or all substeps.",
        results=[inspect(path, args.seed) for path in args.evaluations])
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"contact_geometry.json").write_text(json.dumps(result, indent=2)+"\n")
    for run in result["results"]:
        print(run["evaluation"], run["episode"]["success30"])
        for snapshot in run["snapshots"]:
            print(snapshot["time_sec"], snapshot["original_pad_audit"][:4],
                [(c["finger"], c["geometry_qualifies"], round(c["distal_margin_mm"], 4),
                  round(c["facing_margin"], 4), round(c["side_margin"], 4)) for c in snapshot["contacts"]])


if __name__ == "__main__":
    main()
