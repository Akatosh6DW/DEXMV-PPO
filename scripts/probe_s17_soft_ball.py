"""Test S17 soft contact, material and time-step sensitivity at fixed ball size."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import time

import numpy as np

from probe_s17_ball import load_plan, replay, save_json
from s17_ball import BallGrasp, MASS, OUT, tetra_sphere, CONTACT_RADIUS


def trial(case):
    plan_path, young, timestep, damping, preload, seed, push = case
    started = time.monotonic()
    plan = load_plan(plan_path)
    sim = BallGrasp(plan, young=young, timestep=timestep, damping=damping)
    model = sim.model
    vertices = model.flex_vertbodyid
    if len(set(vertices)) != len(vertices) or not np.isclose(model.body_mass[vertices].sum(), MASS):
        raise ValueError("Expected unique lumped sphere vertex bodies and the declared mass")
    episode, _ = replay(sim, seed, jitter=.002, push=push, preload=preload)
    return dict(young_pa=young, timestep_sec=timestep, damping=damping,
                elapsed_sec=time.monotonic()-started, **episode)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=OUT/"inputs/grasp_plan.json")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--young", type=float, nargs="+", default=[10000.,20000.])
    parser.add_argument("--timestep", type=float, nargs="+", default=[.001,.0005,.00025])
    parser.add_argument("--damping", type=float, nargs="+", default=[.002])
    parser.add_argument("--preload", type=float, nargs="+", default=[0.,.25,.5,1.])
    parser.add_argument("--push", type=float, nargs="+", default=[0.])
    parser.add_argument("--start", type=int, default=5100)
    parser.add_argument("--count", type=int, default=2)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    plan = load_plan(args.plan)
    vertices, tetra = tetra_sphere(plan.diameter/2-CONTACT_RADIUS)
    volume = np.linalg.det(vertices[tetra[:,1:]]-vertices[tetra[:,:1]])/6
    save_json(args.output/"mesh.json", dict(vertices=len(vertices), tetrahedra=len(tetra),
        min_volume_m3=float(volume.min()), max_volume_m3=float(volume.max()),
        solid_volume_m3=float(volume.sum()), outer_radius_m=plan.diameter/2, mass_kg=MASS))
    cases = list(product([args.plan], args.young, args.timestep, args.damping, args.preload,
                        range(args.start,args.start+args.count), args.push))
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(trial, cases, chunksize=1):
            keys = ("young_pa","timestep_sec","damping","preload","seed","push_n","success","lifted",
                    "terminal_hold_sec","peak_strain","post_release_peak_strain","min_volume_ratio")
            print(" ".join(f"{key}={row[key]:.5g}" for key in keys), flush=True)
            rows.append(row)
    save_json(args.output/"episodes.json", rows)


if __name__ == "__main__":
    main()
