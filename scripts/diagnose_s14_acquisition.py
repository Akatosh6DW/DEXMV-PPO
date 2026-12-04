"""Check whether acquisition failures have distinguishable early contact signals."""

import argparse
from pathlib import Path
import pickle
import shutil

import jax
import numpy as np

from run_s14_job import make_env, runner
from run_s14_workspace import WorkspaceTraining
from probe_s14_stochastic_competence import evaluator
from s13_runtime import digest, write_csv, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for name in (Path(__file__).name, "probe_s14_stochastic_competence.py", "run_s14_job.py"):
        shutil.copyfile(Path(__file__).with_name(name), args.output / name)
    inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
    checkpoint = inp.parent / "train/residual_s7101/step_000061440/params.pkl"
    params = pickle.loads(checkpoint.read_bytes())
    seeds = list(range(141400, 141416))
    write_json(args.output / "config.json", dict(seeds=seeds, friction=[.9, .6], horizon=80,
        checkpoint_sha256=digest(checkpoint), reference_sha256=digest(inp / "reference.npz"),
        workspace_radius=.15, deterministic=True, training_updates=0,
        purpose="Four-second acquisition diagnosis, not 30-second success statistics"))
    rows = []
    for friction in (.9, .6):
        env = WorkspaceTraining(make_env("S07", inp / "model.xml", "residual", inp / "reference.npz",
            friction_override=friction, pad_shaping=2., height_weight=5.))
        net, _ = runner.initialize_matched(env, 0, .1)
        trace = jax.device_get(evaluator(env, net, seeds, True, horizon=80)(params))
        assert all(np.isfinite(v).all() for v in trace.values())
        np.savez_compressed(args.output / f"friction_{friction}_trace.npz", **trace)
        for i, seed in enumerate(seeds):
            active = trace["active"][i].astype(bool)
            early = active & (trace["released"][i] == 0)
            audit = trace["pad_audit"][i]
            good, bad = audit[:, :2].mean(axis=1), audit[:, 2:4].mean(axis=1)
            delta = np.linalg.norm(trace["cube_pos"][i, :, :2] - trace["spawn_pos"][i, :, :2], axis=1)
            rows.append(dict(friction=friction, seed=seed, active_steps=int(active.sum()),
                alive_at_4s=bool(trace["alive"][i, -1]), hold_at_4s=float(trace["hold"][i, -1]),
                early_good_fraction=float(good[early].mean()), early_bad_fraction=float(bad[early].mean()),
                early_potential=float(trace["pad_potential"][i, early].mean()),
                early_max_xy_displacement=float(delta[early].max()),
                first_bad_sec=float((np.flatnonzero(early & (bad > 0))[0]+1)*.05)
                    if np.any(early & (bad > 0)) else None,
                early_reward=float(trace["reward"][i, early].sum())))
        write_csv(args.output / "episodes.csv", rows)
        print(friction, [(r["seed"], r["hold_at_4s"], round(r["early_bad_fraction"], 3))
                         for r in rows if r["friction"] == friction], flush=True)
    groups = []
    for friction in (.9, .6):
        for holding in (True, False):
            subset = [r for r in rows if r["friction"] == friction and (r["hold_at_4s"] > 0) == holding]
            groups.append(dict(friction=friction, holding_at_4s=holding, n=len(subset),
                means={key:float(np.mean([r[key] for r in subset])) if subset else None for key in
                    ("early_good_fraction", "early_bad_fraction", "early_potential", "early_max_xy_displacement", "early_reward")}))
    write_json(args.output / "summary.json", dict(status="completed", groups=groups,
        active_control_steps=sum(r["active_steps"] for r in rows), scheduled_vectorized_transitions=2*16*80))


if __name__ == "__main__":
    main()
