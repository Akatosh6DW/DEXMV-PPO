"""Full-horizon S14 evaluation, including the zero-residual prior ablation."""

import argparse
import json
from pathlib import Path
import pickle
import shutil
import sys

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from run_s14_job import CONDITIONS, event_metrics, make_env, runner
from run_s14_phase_guard import PhaseGuard, load_base
from s13_runtime import digest, write_csv, write_json
from s14_assets import model_assets
from s14_checkpoint_interface import critic_context_metadata, motion_metadata
import run_s14_motion_residual as motion_runner
import run_s14_latched_motion as latched_runner
from mujoco_playground._src import wrapper


class FrozenResidual(wrapper.Wrapper):
    """Capture one proposal after acquisition; remove subsequent feedback only."""
    def __init__(self, env, freeze_sec):
        super().__init__(env)
        self.freeze_step = int(round(freeze_sec/env.dt))
        if not 0 <= freeze_sec < 40 or abs(self.freeze_step*env.dt-freeze_sec) > 1e-6:
            raise ValueError("Freeze time must be a control boundary within the rollout")

    def reset(self, key):
        state = self.env.reset(key)
        return state.replace(info=dict(state.info, diagnostic_frozen_residual=jp.zeros(17)))

    def step(self, state, action):
        frozen = jp.where(state.info["step"] == self.freeze_step, action,
                          state.info["diagnostic_frozen_residual"])
        applied = jp.where(state.info["step"] >= self.freeze_step, frozen, action)
        nxt = self.env.step(state, applied)
        return nxt.replace(info=dict(nxt.info, diagnostic_frozen_residual=frozen))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--motion-residual", action="store_true",
                   help="Explicitly evaluate the frozen-base plus motion-gated correction controller")
    p.add_argument("--base-checkpoint", type=Path,
                   help="Relocated frozen base for a phase-guard checkpoint; SHA must match")
    p.add_argument("--diagnostic-acquisition-base", type=Path,
                   help="Evaluation-only hybrid: use this frozen controller before support release")
    p.add_argument("--freeze-residual-after-sec", type=float,
                   help="Diagnostic: capture residual at this time and disable later policy feedback")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--eval-start", type=int, default=140000)
    p.add_argument("--eval-count", type=int, default=16)
    p.add_argument("--conditions", nargs="+", choices=tuple(CONDITIONS), default=list(CONDITIONS))
    args = p.parse_args()
    reference = args.reference or args.input / "reference.npz"
    model = args.input / "model.xml"
    asset_hashes = model_assets(model)
    seeds = list(range(args.eval_start, args.eval_start + args.eval_count))
    args.output.mkdir(parents=True, exist_ok=False)
    sources = args.output / "sources"
    sources.mkdir()
    hashes = {}
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if file and Path(file).resolve().parent == runner.ROOT / "scripts" and file.endswith(".py"):
            path = Path(file).resolve()
            shutil.copyfile(path, sources / path.name)
            hashes[path.name] = digest(path)
    params, guard, base, critic_context, motion = None, None, None, None, None
    if args.checkpoint:
        directory = args.checkpoint.parent
        if not (directory / "run_config.json").exists():
            directory = directory.parent
        old = json.loads((directory / "run_config.json").read_text())
        if "motion_residual" in old or (directory / "motion_residual_config.json").exists():
            if not args.motion_residual:
                p.error("This is a two-network controller; use --motion-residual, never its new actor alone")
            motion = motion_metadata(directory, old)
            implementation = latched_runner if motion.get("gate_memory") == "episode_running_max" else motion_runner
            if digest(Path(implementation.__file__)) != motion["source_sha256"]:
                raise ValueError("Current motion-controller implementation differs from its frozen training source")
            if implementation is latched_runner and digest(Path(motion_runner.__file__)) != motion["instantaneous_source_sha256"]:
                raise ValueError("Current instantaneous gate dependency differs from training")
            base_path = args.base_checkpoint or Path(motion["base_checkpoint"])
            if digest(base_path) != motion["base_checkpoint_sha256"]:
                raise ValueError("Frozen motion-controller base SHA mismatch")
            if digest(reference) != digest(args.input/"reference.npz"):
                raise ValueError("Motion correction requires the unchanged base reference")
            base = load_base(base_path, args.input)
        if old.get("standalone_grasp_policy") is False:
            raise ValueError("This is a correction initializer, not a standalone grasp policy")
        for field, value in dict(model_sha256=digest(model), reference_sha256=digest(reference),
                                 method="residual", actor_dim=123).items():
            if old[field] != value:
                raise ValueError("Checkpoint mismatch: " + field)
        params = pickle.loads(args.checkpoint.read_bytes())
        critic_context = critic_context_metadata(old, params)
        guard_path = directory / "phase_guard_config.json"
        if guard_path.exists():
            if motion is not None:
                raise ValueError("Nested phase and motion controllers are not registered")
            guard = json.loads(guard_path.read_text())
            base_path = args.base_checkpoint or Path(guard["base_checkpoint"])
            if digest(base_path) != guard["base_checkpoint_sha256"]:
                raise ValueError("Frozen acquisition checkpoint SHA mismatch")
            if digest(reference) != digest(args.input / "reference.npz"):
                raise ValueError("A phase guard requires the original base reference")
            base = load_base(base_path, args.input)
    if args.motion_residual and motion is None:
        p.error("--motion-residual requires its explicit composite checkpoint metadata")
    if args.base_checkpoint and guard is None and motion is None:
        p.error("--base-checkpoint requires a composite checkpoint")
    if args.diagnostic_acquisition_base:
        if params is None or guard is not None or motion is not None or args.base_checkpoint:
            p.error("Diagnostic acquisition transfer requires a single residual checkpoint")
        if digest(reference) != digest(args.input / "reference.npz"):
            p.error("Diagnostic acquisition transfer requires the unchanged reference")
        base = load_base(args.diagnostic_acquisition_base, args.input)
        guard = dict(base_checkpoint=str(args.diagnostic_acquisition_base.resolve()),
            base_checkpoint_sha256=digest(args.diagnostic_acquisition_base), switch_sec=3.,
            evaluation_only_transfer=True, trained_with_this_gate=False)
    if args.freeze_residual_after_sec is not None and (params is None or guard is not None):
        p.error("Feedback ablation requires a single residual checkpoint, not a zero or composite controller")
    write_json(args.output / "config.json", dict(seeds=seeds, horizon=800,
        backend=jax.default_backend(), jax_version=jax.__version__,
        jax_default_matmul_precision=jax.config.jax_default_matmul_precision,
        jax_enable_x64=jax.config.jax_enable_x64,
        jax_pmap_shmap_merge=jax.config.jax_pmap_shmap_merge,
        mujoco_version=mujoco.__version__, numpy_version=np.__version__,
        conditions=args.conditions, model=str(model.resolve()), model_sha256=digest(model),
        model_assets_sha256=asset_hashes,
        reference=str(reference.resolve()), reference_sha256=digest(reference),
        checkpoint=str(args.checkpoint.resolve()) if args.checkpoint else None,
        checkpoint_sha256=digest(args.checkpoint) if args.checkpoint else None,
        method=(("frozen_feedback_motion_residual" if args.freeze_residual_after_sec is not None else
                 "motion_residual") if motion else
                "frozen_feedback_residual" if args.freeze_residual_after_sec is not None else
                ("phase_guard_residual" if guard else "residual") if args.checkpoint else "zero_residual_reference"),
        phase_guard=guard,
        motion_residual=motion,
        training_critic_context=critic_context,
        inference_uses_critic=False,
        diagnostic_phase_transfer=args.diagnostic_acquisition_base is not None,
        freeze_residual_after_sec=args.freeze_residual_after_sec,
        feedback_ablation=args.freeze_residual_after_sec is not None,
        applied_action_field="requested_residual; action contains the network proposal",
        source_sha256=hashes, argv=sys.argv, evaluation_only=True))
    rows = []
    for condition in args.conditions:
        if model_assets(model) != asset_hashes:
            raise ValueError("External model assets changed during evaluation")
        env = make_env("S07", model, "residual", reference, condition=condition,
                       pad_shaping=2., height_weight=5.)
        if motion:
            # Freeze the composed total action, not just the new network's
            # proposal while silently leaving a state-dependent gate active.
            if args.freeze_residual_after_sec is not None:
                env = FrozenResidual(env, args.freeze_residual_after_sec)
            controller = (latched_runner.LatchedMotionResidual
                if motion.get("gate_memory") == "episode_running_max" else motion_runner.MotionResidual)
            env = controller(env, base)
        elif guard:
            env = PhaseGuard(env, base, guard["switch_sec"])
        if args.freeze_residual_after_sec is not None and not motion:
            env = FrozenResidual(env, args.freeze_residual_after_sec)
        net, zero = runner.initialize_matched(env, 0, .1)
        _, trace = jax.device_get(runner.evaluator(env, net, seeds)(params if params is not None else zero))
        if not all(np.isfinite(v).all() for v in trace.values()):
            raise FloatingPointError("Nonfinite evaluation")
        if params is None:
            np.testing.assert_array_equal(trace["action"], 0)
        row, episodes = runner.summarize(trace, seeds)
        row.update(event_metrics(trace, episodes, condition), condition=condition)
        for episode in episodes:
            episode["clean_post_event_success"] = (episode["post_event_success"] and
                not episode["forbidden"] and episode["penetration_m"] <= .003)
        row["clean_post_event_success"] = float(np.mean([e["clean_post_event_success"] for e in episodes]))
        rows.append(row)
        write_json(args.output / f"{condition}_episodes.json", episodes)
        np.savez_compressed(args.output / f"{condition}_preview.npz", **{k:v[:4] for k,v in trace.items()})
        write_csv(args.output / "metrics.csv", rows)
        print(json.dumps(row), flush=True)
    if model_assets(model) != asset_hashes:
        raise ValueError("External model assets changed during evaluation")
    write_json(args.output / "summary.json", dict(status="completed", rows=rows,
        active_control_steps=sum(r["actual_eval_steps"] for r in rows),
        scheduled_vectorized_transitions=len(rows)*len(seeds)*800))


if __name__ == "__main__":
    main()
