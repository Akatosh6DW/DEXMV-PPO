"""Diagnose gravity-assisted acquisition, NOT standard task performance."""

import argparse
import json
from pathlib import Path
import pickle

import jax
import numpy as np
from run_s15_gravity_curriculum import assist_object
from run_s15_acquisition_reward import AcquisitionReward
from s15_controllers import INITIALIZE, evaluator, make_env, runner
from s14_assets import model_assets
from s13_runtime import digest, write_csv, write_json


def diagnostic_seeds(start, count):
    if not (count > 0 and 164000 <= start < start+count <= 164032):
        raise ValueError("Assisted diagnostic uses only 164000--164031, not benchmark cases")
    return list(range(start,start+count))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--steps", type=int, nargs="+", required=True)
    p.add_argument("--eval-start", type=int, default=164000)
    p.add_argument("--eval-count", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    seeds = diagnostic_seeds(args.eval_start, args.eval_count)
    cfg = json.loads((args.run/"run_config.json").read_text())
    summary = json.loads((args.run/"summary.json").read_text())
    if (summary["status"] != "completed" or cfg["method"] != "ppo"
            or "gravity_curriculum" not in cfg
            or any(s not in [r["step"] for r in summary["rows"]] for s in args.steps)):
        p.error("Require completed gravity-assisted PPO and measured checkpoints")
    inp = Path(cfg["input"])
    if (digest(inp/"model.xml") != cfg["model_sha256"]
            or digest(inp/"reference.npz") != cfg["reference_sha256"]
            or model_assets(inp/"model.xml") != cfg["s15"]["model_assets_sha256"]):
        raise ValueError("Changed task input")
    for name in ("s15_controllers.py", "run_s05_job.py", "orca_s06_env.py", "orca_s07_env.py",
                 "run_s15_gravity_curriculum.py"):
        if digest(Path(__file__).with_name(name)) != cfg["source_sha256"][name]:
            raise ValueError("Changed controller/physics source: "+name)
    env = make_env("S07", inp/"model.xml", "pure", inp/"reference.npz",
        pad_shaping=cfg["pad_shaping"], height_weight=cfg["height_weight"])
    env = AcquisitionReward(env, cfg["acquisition_reward_variant"]["weight"])
    assistance = assist_object(env,cfg["gravity_curriculum"]["object_gravity_scale"])
    # Explicitly override the training helper's normal-evaluation description.
    assistance.update(training_only=False, evaluation_changed=True,
                      scope="diagnostic in the assisted training domain; NEVER benchmark success")
    net,_ = INITIALIZE(env,0,.1)
    evaluate = evaluator(env,net,seeds)
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output/"config.json", dict(run=str(args.run), checkpoint_steps=args.steps,
        seeds=seeds, gravity_assistance=assistance, backend=jax.default_backend(), training_updates=0,
        config_sha256=digest(args.run/"run_config.json"), source_sha256=digest(Path(__file__))))
    rows = []
    for step in args.steps:
        checkpoint = args.run/f"step_{step:09d}"/"params.pkl"
        params = pickle.loads(checkpoint.read_bytes())
        if not all(np.isfinite(x).all() for x in jax.tree_util.tree_leaves(params)):
            raise ValueError("Nonfinite policy")
        initial, trace = jax.device_get(evaluate(params))
        if not all(np.isfinite(x).all() for x in trace.values()):
            raise FloatingPointError("Nonfinite assisted rollout")
        ordinary, episodes = runner.summarize(trace,seeds)
        active = trace["active"].astype(bool)
        row = dict(step=step, **{"assisted_"+k:v for k,v in ordinary.items()},
            active_thumb_fraction=float(np.mean(trace["thumb"][active]>0)),
            active_strict_pair_fraction=float(np.mean(trace["pad_pair"][active])),
            episodes_with_any_thumb=int(sum(np.any(trace["thumb"][i][active[i]]>0) for i in range(len(seeds)))),
            episodes_with_any_strict_pair=int(sum(np.any(trace["pad_pair"][i][active[i]]>0) for i in range(len(seeds)))))
        rows.append(row)
        folder = args.output/f"step_{step:09d}"
        folder.mkdir()
        write_json(folder/"assisted_episodes.json",episodes)
        np.savez_compressed(folder/"trajectories.npz",**trace)
        np.savez_compressed(folder/"initial_states.npz",qpos=initial,seeds=seeds)
        write_json(folder/"provenance.json",dict(checkpoint_sha256=digest(checkpoint)))
        write_csv(args.output/"assisted_metrics.csv",rows)
        print(json.dumps(row),flush=True)
    write_json(args.output/"summary.json",dict(status="completed",rows=rows,standard_task_success_measured=False))


if __name__ == "__main__":
    main()
