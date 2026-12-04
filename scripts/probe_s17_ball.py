"""Screen hand-sized spheres with fixed video stages and score native replay."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

import numpy as np

from s17_ball import BallGrasp, DT, END_SEC, GraspPlan, HOLD_SEC, OUT, fit_plan


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=lambda a: a.tolist())+"\n")


def load_plan(path):
    fields = json.loads(Path(path).read_text())
    for key in ("relative_center", "ctrl_open", "ctrl_touch", "ctrl_press"):
        fields[key] = np.asarray(fields[key])
    return GraspPlan(**fields)


def replay(sim, seed, *, jitter=0., push=0., preload=1., precise=True, policy=None, trace=False,
           course=1., grader=None):
    sim.reset(seed, jitter=jitter, push=push, preload=preload, course=course)
    rows = []
    for i in range(round(END_SEC/DT)):
        target = sim.reference((i+1)*DT) if policy is None else policy(sim)
        row = sim.step(target, precise=precise)
        if trace:
            d = sim.data
            row.update(ctrl=d.ctrl.copy(), qpos=d.qpos.copy(), qvel=d.qvel.copy(),
                       mocap_pos=d.mocap_pos.copy(), mocap_quat=d.mocap_quat.copy())
        rows.append(row)
        if not row["alive"]:
            break
    final = rows[-1]
    post = [r for r in rows if r["time"] >= 4.6]
    result = dict(seed=seed, jitter_m=jitter, push_n=push, preload=preload,
                  success=final["alive"] and final["hold_sec"] >= HOLD_SEC-1e-8,
                  lifted=any(r["lifted"] for r in rows), survived=final["alive"],
                  numerical_ok=final["numerical_ok"], physics_error=sim.physics_error,
                  simulated_sec=final["time"], longest_hold_sec=final["best_hold_sec"],
                  terminal_hold_sec=final["hold_sec"], final_center_m=final["center"],
                  final_clean_load_n=final["loads"], peak_force_n=max(r["peak_force_n"] for r in rows),
                  peak_penetration_m=max(r["depth_m"] for r in rows),
                  peak_strain=max(r["strain"] for r in rows),
                  post_release_peak_strain=max((r["strain"] for r in post), default=0.),
                  post_release_forbidden_force_n=max((r["forbidden_force_n"] for r in post), default=0.),
                  post_release_support_n=max((r["tray_force_n"] for r in post), default=0.),
                  min_volume_ratio=min(r["min_volume"] for r in rows),
                  return_sum=sum(r["reward"] for r in rows))
    if grader is not None:
        result.update(grader(rows))
    return result, {key: np.asarray([row[key] for row in rows]) for key in rows[0]} if trace else None


def nominate(spec):
    diameter, azimuth, elevation, seed, rotation = spec
    plan, fit = fit_plan(diameter, azimuth, elevation, seed, rotation)
    sim = BallGrasp(plan)
    replays = [replay(sim, 0, preload=p, precise=False)[0] for p in (.5, 1., 1.8)]
    return dict(spec=spec, fit=fit, plan=asdict(plan), replays=replays)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT/"diameter_screen.jsonl")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    azimuths = ((-15,-143,174,130), (0,-135,178,130), (-25,-150,175,143),
                (-28,-153,153), (-8,-143,160), (-25,-155,173))
    elevations = ((0,0,0,0), (-18,10,10,10), (5,3,8,3), (5,20,20,20))
    cases = [(d, angles, el[:len(angles)], seed, rot) for d, angles, el, seed, rot in
             product((.038,.044,.050,.056,.065), azimuths, elevations, (0,2), (155.,180.,205.))]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool, args.output.open("x") as out:
        for i, row in enumerate(pool.map(nominate, cases, chunksize=1)):
            out.write(json.dumps(row, default=lambda a:a.tolist())+"\n")
            out.flush()
            best = max(r["longest_hold_sec"] for r in row["replays"])
            if best >= HOLD_SEC-1e-8 or i % 60 == 0:
                print(i, row["spec"], round(best, 3), flush=True)


if __name__ == "__main__":
    main()
