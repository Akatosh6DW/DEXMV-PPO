"""Separate, matched three-family base learning and frozen-base adaptation.

Historical S14 entries are not patched on disk. All runtime hooks are restored
on exit; the original runner still owns source snapshots and BC validation.
"""

import argparse
import json
from pathlib import Path
import pickle
import sys

import jax
import numpy as np

from s15_controllers import (METHODS, INITIALIZE, DisturbanceCorrection,
    evaluator, load_parent, make_env, runner, zero_mean_copy)
from run_s14_job import event_metrics
from run_s14_workspace import WorkspaceTraining
from run_s09_transition_ppo import transition_wrap
from run_s09_constrained_ppo import OptimizerProxy
from s14_assets import model_assets
from s13_runtime import digest, write_csv, write_json


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--stage", choices=("collect", "base", "adapt"), required=True)
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--train-condition", choices=("nominal", "push960"), default="nominal")
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    args, rest = parser.parse_known_args()

    def value(flag):
        return rest[rest.index(flag)+1]

    output, inp = Path(value("--output")), Path(value("--input"))
    method, seed = value("--method"), int(value("--seed"))
    if not output.resolve().is_relative_to(runner.ROOT/"artifacts/orca_benchmark_suite/S15"):
        parser.error("Use the independent S15 output root")
    if output.exists() or "--checkpoint" in rest:
        parser.error("Use fresh outputs; this entry does not implement optimizer continuation")
    if args.stage == "collect":
        if method != "collect" or int(value("--steps")) or args.base_checkpoint:
            parser.error("Collection requires collect method, zero training, no base")
    elif method not in METHODS:
        parser.error("Select ppo, guided or residual")
    if (args.stage == "adapt") != bool(args.base_checkpoint):
        parser.error("Only adaptation requires --base-checkpoint")
    if args.stage != "adapt" and args.train_condition != "nominal":
        parser.error("Stage-one learning and demonstration collection are nominal")
    if not 0 < args.critic_lr <= .001:
        parser.error("Invalid critic learning rate")
    if args.stage == "adapt" and "--dataset" in rest:
        parser.error("No new BC in adaptation; freeze the specified base")
    base, base_config = (load_parent(args.base_checkpoint, inp, method)
        if args.stage == "adapt" else (None, None))
    arm = "residual" if method == "residual" else "pure"
    if args.stage == "adapt":
        env = make_env("S07", inp/"model.xml", arm, inp/"reference.npz")
        # Fresh identical hidden/critic parameters across families, never copied
        # from a more heavily trained parent. All correction mean heads are zero.
        _, initial = INITIALIZE(env, seed, .1)
        initial = jax.device_get(zero_mean_copy(initial))
        initial_dir = output.with_name(output.name+"_initialization")
        initial_dir.mkdir(parents=True, exist_ok=False)
        checkpoint = initial_dir/"params.pkl"
        checkpoint.write_bytes(pickle.dumps(initial))
        write_json(initial_dir/"run_config.json", dict(method=method, actor_dim=123, critic_dim=140,
            model_sha256=digest(inp/"model.xml"), reference_sha256=digest(inp/"reference.npz"),
            standalone_grasp_policy=False, role="fresh zero-mean correction initializer"))
        rest.extend(["--checkpoint", str(checkpoint)])
    metadata = dict(stage=args.stage, method=method, train_condition=args.train_condition,
        parent_checkpoint=str(args.base_checkpoint.absolute()) if base is not None else None,
        parent_sha256=digest(args.base_checkpoint) if base is not None else None,
        parent_training_steps=base_config["steps"] if base_config else 0,
        parent_seed=base_config["seed"] if base_config else None,
        fresh_corrector=base is not None, correction_bound_rad=.08,
        controller="S15 physical-unit latched correction" if base is not None else "standalone",
        saturation="residual reference tube versus absolute joint limits; report clipping",
        force_frame="world", force_point="cube body center of mass", force_unit="N",
        force_sample="input control interval; saved qpos is its end state",
        model_assets_sha256=model_assets(inp/"model.xml"),
        protocol_scope="development; never an automatic final validation claim",
        argv=sys.argv.copy())
    original_factory, original_evaluator = runner.OrcaS05Grasp, runner.evaluator
    original_train, original_optax = runner.train.train, runner.train.optax
    rows = []

    def factory(model, control_arm, reference, **kwargs):
        env = make_env("S07", model, control_arm, reference, condition="nominal", **kwargs)
        return DisturbanceCorrection(env, base) if base is not None else env

    def train(*values, **kwargs):
        nominal = kwargs["environment"]
        env = make_env("S07", inp/"model.xml", arm, inp/"reference.npz",
            condition=args.train_condition, pad_shaping=nominal.pad_shaping,
            height_weight=nominal.height_weight)
        if base is not None:
            env = DisturbanceCorrection(env, base)
        kwargs.update(environment=WorkspaceTraining(env, .15), wrap_env_fn=transition_wrap,
            log_training_metrics=True, training_metrics_steps=2560)
        runner.train.optax = OptimizerProxy(original_optax, args.critic_lr)
        metadata.update(actor_lr=kwargs["learning_rate"], critic_lr=args.critic_lr,
            workspace_radius_m=.15, ordinary_ppo_loss=True, optimizer_reset=True,
            num_envs=kwargs["num_envs"], batch_size=kwargs["batch_size"],
            unroll_length=kwargs["unroll_length"], num_minibatches=kwargs["num_minibatches"],
            num_updates_per_batch=kwargs["num_updates_per_batch"])
        write_json(output/"s15_config.json", metadata)
        path = output/"run_config.json"
        config = json.loads(path.read_text())
        config["s15"] = metadata
        config["standalone_grasp_policy"] = base is None
        write_json(path, config)
        seeds = list(range(int(value("--eval-start")), int(value("--eval-start"))+int(value("--eval-count"))))
        push_env = make_env("S07", inp/"model.xml", arm, inp/"reference.npz", condition="push960",
            pad_shaping=nominal.pad_shaping, height_weight=nominal.height_weight)
        if base is not None:
            push_env = DisturbanceCorrection(push_env, base)
        net, _ = INITIALIZE(nominal, seed, .1)
        evaluate_push = evaluator(push_env, net, seeds)
        original_callback = kwargs["policy_params_fn"]

        def callback(step, policy, params):
            original_callback(step, policy, params)
            _, trace = jax.device_get(evaluate_push(params))
            if not all(np.isfinite(v).all() for v in trace.values()):
                raise FloatingPointError("Nonfinite push evaluation")
            row, episodes = runner.summarize(trace, seeds)
            row.update(event_metrics(trace, episodes, "push960"), step=int(step), condition="push960",
                correction_clip_fraction=float(np.mean(trace["correction_clip_fraction"][trace["active"].astype(bool)])))
            rows.append(row)
            directory = output/f"step_{int(step):09d}"
            write_json(directory/"push960_episodes.json", episodes)
            np.savez_compressed(directory/"push960_preview.npz", **{k:v[:4] for k,v in trace.items()})
            write_csv(output/"robustness_metrics.csv", rows)
            print("ROBUST", json.dumps(row), flush=True)

        kwargs["policy_params_fn"] = callback
        return original_train(*values, **kwargs)

    runner.OrcaS05Grasp, runner.evaluator, runner.train.train = factory, evaluator, train
    sys.argv = [sys.argv[0], *rest]
    try:
        runner.main()
        if args.stage == "collect":
            write_json(output/"s15_config.json", metadata)
        if rows:
            result = {}
            for key in ("success30", "clean_sustained_post_event_success", "pre_event_valid",
                    "pad_hold_sec", "correction_clip_fraction"):
                best = max(rows, key=lambda r:r[key])
                result[key] = dict(first=rows[0][key], last=rows[-1][key], max=best[key], best_step=best["step"])
            write_json(output/"robustness_summary.json", result)
    finally:
        runner.OrcaS05Grasp, runner.evaluator = original_factory, original_evaluator
        runner.train.train, runner.train.optax = original_train, original_optax


if __name__ == "__main__":
    main()
