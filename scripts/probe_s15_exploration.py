"""Fixed-weight exploration diagnostic; never a held-out performance claim."""

import argparse
import json
from pathlib import Path
import shutil

import jax
import numpy as np

from probe_s14_stochastic_competence import evaluator
from probe_s15_assisted import diagnostic_seeds
from run_s09_bc_trust import with_std
from run_s14_workspace import WorkspaceTraining
from run_s15_acquisition_reward import AcquisitionReward
from s14_assets import model_assets
from s15_controllers import INITIALIZE, load_parent, make_env, runner
from s13_runtime import digest, write_csv, write_json


def unchanged_mean(before, after):
    """The scale-head ablation must not replace the actor mean or critic."""
    for index in (0, 2):
        for a, b in zip(jax.tree_util.tree_leaves(before[index]),
                        jax.tree_util.tree_leaves(after[index])):
            np.testing.assert_array_equal(a, b)
    for name, layer in before[1]["params"].items():
        for field, value in layer.items():
            other = after[1]["params"][name][field]
            if name == "hidden_2":
                value, other = value[..., :17], other[..., :17]
            np.testing.assert_array_equal(value, other)


def noise_levels(values):
    if (not values or len(values) != len(set(values)) or
            any(not np.isfinite(v) or not .001 < v <= .5 for v in values)):
        raise ValueError("Require unique finite latent std values in (.001, .5]")
    return values


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--step", type=int, default=0)
    p.add_argument("--eval-start", type=int, default=164008)
    p.add_argument("--eval-count", type=int, default=4)
    p.add_argument("--noise-stds", type=float, nargs="+", default=[.03])
    p.add_argument("--sample-only", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    levels = noise_levels(args.noise_stds)
    seeds = diagnostic_seeds(args.eval_start, args.eval_count)
    cfg = json.loads((args.run/"run_config.json").read_text())
    summary = json.loads((args.run/"summary.json").read_text())
    if summary["status"] != "completed" or args.step not in [r["step"] for r in summary["rows"]]:
        p.error("Require a completed measured standalone checkpoint")
    if cfg["s15"]["stage"] != "base" or any(k in cfg for k in (
            "gravity_curriculum", "curriculum", "contact_failure_variant")):
        p.error("Use a full-task base without training-only environment interventions")
    inp = Path(cfg["input"])
    checkpoint = args.run/f"step_{args.step:09d}"/"params.pkl"
    params, _ = load_parent(checkpoint, inp, cfg["method"])
    if model_assets(inp/"model.xml") != cfg["s15"]["model_assets_sha256"]:
        raise ValueError("Changed model assets")
    for name in ("s15_controllers.py", "run_s05_job.py", "orca_s07_env.py", "orca_s06_env.py"):
        if digest(Path(__file__).with_name(name)) != cfg["source_sha256"][name]:
            raise ValueError("Changed source: "+name)
    arm = "residual" if cfg["method"] == "residual" else "pure"
    env = make_env("S07",inp/"model.xml",arm,inp/"reference.npz",
        condition="nominal",pad_shaping=cfg["pad_shaping"],height_weight=cfg["height_weight"])
    if "acquisition_reward_variant" in cfg:
        env = AcquisitionReward(env,cfg["acquisition_reward_variant"]["weight"])
    env = WorkspaceTraining(env,.15)
    net, _ = INITIALIZE(env,0,.1)
    variants=[]
    for std in levels:
        changed=with_std(params,std)
        unchanged_mean(params,changed)
        variants.append(("std"+str(std).replace(".",""),changed))
    args.output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(Path(__file__),args.output/Path(__file__).name)
    write_json(args.output/"config.json",dict(run=str(args.run),step=args.step,
        seeds=seeds,checkpoint_sha256=digest(checkpoint),input_config_sha256=digest(args.run/"run_config.json"),
        backend=jax.default_backend(),training_updates=0,mean_weights_changed=False,
        requested_noise_stds=levels,sample_only=args.sample_only,
        workspace_radius_m=.15,condition="nominal",sample_key="initial seed + 900000, split each step",
        scope="training exploration diagnosis, not benchmark or new learning",
        source_sha256={n:digest(Path(__file__).with_name(n)) for n in (
            Path(__file__).name,"probe_s14_stochastic_competence.py","run_s09_bc_trust.py")}))
    initial = np.stack([np.asarray(env.reset(jax.random.PRNGKey(s)).data.qpos) for s in seeds])
    np.savez_compressed(args.output/"initial_states.npz",qpos=initial,seeds=seeds)
    rows=[]
    sampled=evaluator(env,net,seeds,False)
    evaluations=[] if args.sample_only else [
        ("mean",params,evaluator(env,net,seeds,True)),("inherited_noise",params,sampled)]
    evaluations.extend((name,values,sampled) for name,values in variants)
    for mode, values, evaluate in evaluations:
        trace=jax.device_get(evaluate(values))
        if not all(np.isfinite(v).all() for v in trace.values()):
            raise FloatingPointError("Nonfinite trace")
        row,episodes=runner.summarize(trace,seeds)
        active=trace["active"].astype(bool)
        row.update(mode=mode,active_steps=int(active.sum()),
            strict_pair_fraction=float(trace["pad_pair"][active].mean()),
            wrong_side_fraction=float(np.any(trace["pad_audit"][active,2:4]>0,axis=1).mean()))
        rows.append(row)
        np.savez_compressed(args.output/f"{mode}_trace.npz",**trace)
        write_json(args.output/f"{mode}_episodes.json",episodes)
        write_csv(args.output/"metrics.csv",rows)
        print(json.dumps(row),flush=True)
    write_json(args.output/"summary.json",dict(status="completed",rows=rows,training_updates=0))


if __name__ == "__main__":
    main()
