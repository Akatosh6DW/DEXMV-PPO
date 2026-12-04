"""Compare independent geometry and video-derived command sequences from open hand."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from orca_residual_controls import load_reference
from run_s16_curriculum import geometric_pose
from run_s14_job import event_metrics
from s13_runtime import digest, write_csv, write_json
from s15_controllers import INITIALIZE, evaluator, make_env, runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--geometry-probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra-geometry-preload-rad", type=float, default=0.)
    args = parser.parse_args()
    if (jax.default_backend() != "cpu" or jax.config.jax_default_matmul_precision != "highest"
            or jax.config.jax_pmap_shmap_merge):
        parser.error("Use the same CPU precision settings for both references")
    if not 0 <= args.extra_geometry_preload_rad <= .035:
        parser.error("Keep total geometry preload within the fitted sweep")
    model, packet = args.input/"model.xml", args.input/"reference.npz"
    _, geom_target, geometry_metadata = geometric_pose(args.input, args.geometry_probe)
    geom_target[[8, 9, 11, 12, 15, 16]] += args.extra_geometry_preload_rad
    seeds = list(range(170204, 170208))
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = dict(model_sha256=digest(model), reference_sha256=digest(packet), seeds=seeds,
        geometry=geometry_metadata, geometry_close_sec=1.5, ppo_updates=0,
        extra_geometry_preload_rad=args.extra_geometry_preload_rad,
        source_sha256=digest(Path(__file__)),
        geometry_source_sha256=digest(Path(__file__).with_name("run_s16_curriculum.py")),
        scope="development comparison of standalone references with identical physical reset")
    write_json(args.output/"config.json", metadata)
    rows = []
    for condition in ("nominal", "push960"):
        env = make_env("S07", model, "pure", packet, condition=condition, height_weight=5.)
        initial = np.asarray(env._config.initial_ctrl)
        net, params = INITIALIZE(env, 0, .1)
        geom_target = np.clip(geom_target, *env.mj_model.actuator_ctrlrange.T)
        fraction = np.minimum((np.arange(800) + 1) * env.dt / 1.5, 1.)[:, None]
        geometry = initial + fraction * (geom_target - initial)
        controls_by_source = [("geometry", geometry)]
        if not args.extra_geometry_preload_rad:
            video, _ = load_reference(packet, env._lowers, env._uppers, initial, env.dt, 800,
                                      env._config.max_ctrl_delta)
            controls_by_source.append(("video", video))
        for name, controls in controls_by_source:
            initial_qpos, trace = jax.device_get(evaluator(env, net, seeds, jp.asarray(controls))(params))
            if not np.isfinite(initial_qpos).all() or not all(np.isfinite(v).all() for v in trace.values()):
                raise FloatingPointError(f"Nonfinite {name} {condition} playback")
            row, episodes = runner.summarize(trace, seeds)
            row.update(event_metrics(trace, episodes, condition), source=name, condition=condition)
            directory = args.output/condition/name
            directory.mkdir(parents=True)
            write_json(directory/"episodes.json", episodes)
            np.savez_compressed(directory/"trajectories.npz", **trace)
            np.savez_compressed(directory/"initial_states.npz", qpos=initial_qpos, seeds=seeds)
            rows.append(row)
            write_csv(args.output/"metrics.csv", rows)
            print(json.dumps(row), flush=True)
    write_json(args.output/"summary.json", dict(status="completed", rows=rows, ppo_updates=0))


if __name__ == "__main__":
    main()
