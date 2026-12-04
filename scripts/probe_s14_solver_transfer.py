"""Full-rollout solver sensitivity of a frozen policy, never a learning result."""

import argparse
from pathlib import Path
import pickle
import shutil

import jax
import numpy as np

from run_s14_job import CONDITIONS, event_metrics, make_env, runner
from s13_runtime import digest, write_csv, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for name in (Path(__file__).name, "run_s14_job.py", "run_s05_job.py"):
        shutil.copyfile(Path(__file__).with_name(name), args.output/name)
    inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
    checkpoint = inp.parent.parent / "S14/E07_curriculum90/step_000040960/params.pkl"
    params = pickle.loads(checkpoint.read_bytes())
    seeds = list(range(141700, 141704))
    variants = [("original", 4., 0), ("impratio40", 40., 0), ("noslip3", 4., 3)]
    write_json(args.output/"config.json", dict(seeds=seeds, variants=variants, horizon=800,
        checkpoint_sha256=digest(checkpoint), reference_sha256=digest(inp/"reference.npz"),
        model_sha256=digest(inp/"model.xml"), conditions=CONDITIONS,
        purpose="Frozen-policy solver sensitivity; no PPO or new performance claim"))
    rows = []
    for label, impratio, noslip in variants:
        for condition in CONDITIONS:
            env = make_env("S07", inp/"model.xml", "residual", inp/"reference.npz",
                           condition=condition, pad_shaping=2., height_weight=5.)
            assert env.mj_model.opt.impratio == 4. and env.mj_model.opt.noslip_iterations == 0
            env.mj_model.opt.impratio = impratio
            env.mj_model.opt.noslip_iterations = noslip
            net, _ = runner.initialize_matched(env, 0, .1)
            _, trace = jax.device_get(runner.evaluator(env, net, seeds)(params))
            assert all(np.isfinite(v).all() for v in trace.values())
            row, episodes = runner.summarize(trace, seeds)
            row.update(event_metrics(trace, episodes, condition), condition=condition, variant=label)
            row["clean_post_event_success"] = np.mean([e["post_event_success"] and
                not e["forbidden"] and e["penetration_m"] <= .003 for e in episodes]).item()
            write_json(args.output/f"{label}_{condition}_episodes.json", episodes)
            np.savez_compressed(args.output/f"{label}_{condition}_trace.npz", **trace)
            rows.append(row)
            write_csv(args.output/"metrics.csv", rows)
            print(row, flush=True)
    write_json(args.output/"summary.json", dict(status="completed", rows=rows,
        active_control_steps=sum(r["actual_eval_steps"] for r in rows),
        warning="Changing the simulator is not an algorithm gain; fixed historical model remains intact"))


if __name__ == "__main__":
    main()
