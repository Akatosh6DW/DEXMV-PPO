"""Controlled residual-PPO continuation with held-out robustness evaluation.

Training and evaluation own separate native MuJoCo models. Historical runners,
reward functions, references and S13 records are never modified.
"""

import argparse
import functools
import json
from pathlib import Path
import sys

import run_s05_job as runner
import run_s08_job as wrap_runner
import jax
import mujoco
import numpy as np

from orca_s07_env import OrcaS07Grasp
from orca_s08_env import OrcaS08Grasp
from s13_runtime import digest, write_csv, write_json


CONDITIONS = {
    "nominal": dict(friction=1., mass=1., push=0.),
    "friction60": dict(friction=.6, mass=1., push=0.),
    "push960": dict(friction=1., mass=1., push=9.6),
    "mass200": dict(friction=1., mass=2., push=0.),
}


def make_env(task, model, arm, reference, *, condition="nominal", friction_override=None, **kwargs):
    cls = OrcaS07Grasp if task == "S07" else OrcaS08Grasp
    env = cls(model, arm, reference, **kwargs)
    spec = CONDITIONS[condition]
    m = env.mj_model
    friction = spec["friction"] if friction_override is None else float(friction_override)
    if not .4 <= friction <= 1.4:
        raise ValueError("Friction scale outside the S14 development range")
    m.geom_friction[m.geom_contype != 0, 0] *= friction
    bid = m.body("cube").id
    m.body_mass[bid] *= spec["mass"]
    m.body_inertia[bid] *= spec["mass"]
    mujoco.mj_setConst(m, mujoco.MjData(m))
    env.settings["push_force"] = spec["push"]
    return env


def event_metrics(trace, episodes, condition):
    for i, episode in enumerate(episodes):
        # Output sample 200 is the transition at input t=10.0 s; the force
        # stops at input step 204. Never count pre-event holding as recovery.
        valid = (trace["hold"][i] > 0) & trace["alive"][i].astype(bool)
        reached = bool(trace["alive"][i, 199])
        eligible = reached and bool(valid[199])
        recovered_at = None
        for start in range(204, 264 + 1):
            if valid[start:start + 40].all():
                recovered_at = (start - 204) * .05
                break
        maintained = eligible and bool(valid[200:304].all())
        lost_before_recovery = (recovered_at is not None and
            not valid[200:204 + int(round(recovered_at / .05))].all())
        episode.update(event_applied=condition == "push960", pre_event_valid=eligible,
                       maintained=maintained,
                       post_event_success=eligible and recovered_at is not None,
                       recovered=eligible and lost_before_recovery,
                       recovery_delay_sec=recovered_at if eligible else None,
                       actual_control_steps=int(np.sum(trace["active"][i])))
        clean = not episode.get("forbidden", True) and episode.get("penetration_m", float("inf")) <= .003
        start = 204 + int(round(recovered_at / .05)) if recovered_at is not None else len(valid)
        sustained = (condition == "push960" and eligible and recovered_at is not None
                     and clean and bool(valid[start:].all()))
        episode.update(final_pad_hold_sec=float(trace["hold"][i, -1]),
            clean_sustained_post_event_success=sustained,
            clean_sustained_recovery=sustained and lost_before_recovery)
        if "cube_z" in trace and "spawn_z" in trace:
            # Success uses spawn_z - 10 mm. Expose margin to identify cases
            # that pass by only micrometers instead of stable height control.
            margin = 1000 * (trace["cube_z"][i] - trace["spawn_z"][i] + .01)
            released = trace["active"][i].astype(bool) & (trace["released"][i] > 0)
            episode.update(final_height_margin_mm=float(margin[-1]),
                min_released_height_margin_mm=float(margin[released].min()) if released.any() else None)
    return dict(post_event_success=float(np.mean([e["post_event_success"] for e in episodes])),
                pre_event_valid=float(np.mean([e["pre_event_valid"] for e in episodes])),
                maintained=float(np.mean([e["maintained"] for e in episodes])),
                recovered=float(np.mean([e["recovered"] for e in episodes])),
                clean_sustained_post_event_success=float(np.mean([
                    e["clean_sustained_post_event_success"] for e in episodes])),
                clean_sustained_recovery=float(np.mean([e["clean_sustained_recovery"] for e in episodes])),
                actual_eval_steps=sum(e["actual_control_steps"] for e in episodes))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--task", choices=("S07", "S08"), default="S07")
    parser.add_argument("--train-condition", choices=tuple(CONDITIONS), default="nominal")
    parser.add_argument("--train-friction", type=float)
    parser.add_argument("--log-training-metrics", action="store_true")
    args, rest = parser.parse_known_args()
    def value(flag):
        return rest[rest.index(flag) + 1]
    if "--checkpoint" not in rest or value("--method") != "residual":
        parser.error("Use a frozen residual checkpoint for this controlled continuation")
    if int(value("--steps")) <= 0:
        parser.error("This training entry requires positive --steps")
    output, inp = Path(value("--output")), Path(value("--input"))
    if not output.resolve().is_relative_to(runner.ROOT / "artifacts/orca_benchmark_suite/S14"):
        parser.error("Write only to the independent S14 root")
    evaluate_base = runner.evaluator if args.task == "S07" else wrap_runner.evaluator
    summarize = runner.summarize if args.task == "S07" else wrap_runner.summarize
    original_train = runner.train.train
    rows = []

    def train(*values, **kwargs):
        if args.log_training_metrics:
            kwargs.update(log_training_metrics=True, training_metrics_steps=2560)
        nominal = kwargs["environment"]
        kwargs["environment"] = make_env(args.task, inp / "model.xml", "residual",
            inp / "reference.npz", condition=args.train_condition,
            friction_override=args.train_friction,
            pad_shaping=nominal.pad_shaping, height_weight=nominal.height_weight)
        assert kwargs["environment"].mj_model is not nominal.mj_model
        net, _ = runner.initialize_matched(nominal, 0, .1)
        seeds = list(range(int(value("--eval-start")),
                           int(value("--eval-start")) + int(value("--eval-count"))))
        evaluations = {}
        evaluation_settings = {name: dict(condition=name) for name in CONDITIONS}
        if args.train_friction is not None:
            evaluation_settings["training_condition"] = dict(condition=args.train_condition,
                                                              friction_override=args.train_friction)
        for name, physical_settings in evaluation_settings.items():
            env = make_env(args.task, inp / "model.xml", "residual", inp / "reference.npz",
                           **physical_settings, pad_shaping=nominal.pad_shaping,
                           height_weight=nominal.height_weight)
            evaluations[name] = evaluate_base(env, net, seeds)
        original_callback = kwargs["policy_params_fn"]

        def callback(step, policy, params):
            original_callback(step, policy, params)
            directory = output / f"step_{int(step):09d}"
            for name, evaluate in evaluations.items():
                _, trace = jax.device_get(evaluate(params))
                if not all(np.isfinite(a).all() for a in trace.values()):
                    raise FloatingPointError("Nonfinite evaluation")
                row, episodes = summarize(trace, seeds)
                row.update(event_metrics(trace, episodes, name), condition=name, step=int(step))
                rows.append(row)
                write_json(directory / f"{name}_episodes.json", episodes)
                # Keep one deterministic preview; full episode statistics are
                # retained for every seed, including unsuccessful trials.
                np.savez_compressed(directory / f"{name}_preview.npz",
                                    **{k: v[:1] for k, v in trace.items()})
                write_csv(output / "robustness_metrics.csv", rows)
                print("ROBUST", json.dumps(row), flush=True)

        kwargs["policy_params_fn"] = callback
        write_json(output / "s14_config.json", dict(task=args.task,
            train_condition=args.train_condition, conditions=CONDITIONS, eval_seeds=seeds,
            train_friction_scale=(args.train_friction if args.train_friction is not None
                                  else CONDITIONS[args.train_condition]["friction"]),
            action="q_ref + 0.08*tanh(PPO)", reward="historical unchanged",
            inherited_exploration=True, optimizer="reset Adam; actor and critic restored",
            log_training_metrics=args.log_training_metrics,
            evaluation_training_models_separate=True,
            script_sha256=digest(Path(__file__)), checkpoint_sha256=digest(value("--checkpoint")),
            argv=sys.argv, selection="development only; independent final seeds reserved"))
        return original_train(*values, **kwargs)

    runner.OrcaS05Grasp = functools.partial(make_env, args.task)
    runner.evaluator = evaluate_base
    runner.summarize = summarize
    if args.task == "S08":
        runner.initial_gate = wrap_runner.initial_gate
    runner.train.train = train
    sys.argv = [sys.argv[0], *rest]
    try:
        runner.main()
        summary = {}
        for condition in dict.fromkeys(row["condition"] for row in rows):
            selected = [r for r in rows if r["condition"] == condition]
            summary[condition] = {}
            for metric in ("success30", "pad_hold_sec", "post_event_success"):
                best = max(selected, key=lambda r: r[metric])
                summary[condition][metric] = dict(first=selected[0][metric],
                    last=selected[-1][metric], max=best[metric], best_step=best["step"])
        write_json(output / "robustness_summary.json", summary)
    finally:
        runner.train.train = original_train


if __name__ == "__main__":
    main()
