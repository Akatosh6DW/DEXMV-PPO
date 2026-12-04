"""CPU half-timestep sensitivity of complete registered motion controllers.

Weights are validated against their original model BEFORE the explicit model
transfer. No policy is retrained and no reference or success rule is changed.
"""

import argparse
import json
from pathlib import Path
import pickle
import shutil
import sys
import xml.etree.ElementTree as ET

import jax
import mujoco
import numpy as np

from freeze_s14_selection import configuration
from run_s14_job import event_metrics, make_env, runner
import run_s14_latched_motion as latched
import run_s14_motion_residual as instantaneous
from run_s14_phase_guard import load_base
from s13_runtime import digest, write_csv, write_json
from s14_assets import model_assets
from s14_composite_provenance import validate_origin
from s14_checkpoint_interface import critic_context_metadata


def half_step_model(source, target):
    assets = model_assets(source)
    before = mujoco.MjModel.from_xml_path(str(source))
    if before.opt.timestep != .001 or before.opt.noslip_iterations != 3:
        raise ValueError("Expected the audited 1ms/NoSlip3 contact model")
    tree = ET.parse(source)
    option = tree.getroot().find("option")
    if option is None:
        raise ValueError("Explicit option element required")
    option.set("timestep", "0.0005")
    tree.write(target, encoding="utf-8")
    after = mujoco.MjModel.from_xml_path(str(target))
    fields = ("geom_type", "geom_contype", "geom_conaffinity", "geom_friction", "geom_solref",
        "geom_solimp", "geom_size", "geom_pos", "geom_quat", "body_mass", "body_inertia",
        "body_pos", "body_quat", "actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange",
        "actuator_trnid", "jnt_range", "qpos0")
    for field in fields:
        np.testing.assert_array_equal(getattr(before, field), getattr(after, field))
    if assets != model_assets(source) or assets != model_assets(target):
        raise ValueError("External assets differ after timestep-only transfer")
    return fields


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--eval-start", type=int, default=140000)
    p.add_argument("--eval-count", type=int, default=16)
    args = p.parse_args()
    seeds = list(range(args.eval_start, args.eval_start+args.eval_count))
    if not seeds or any(not 140000 <= s < 140032 for s in seeds):
        p.error("This sensitivity diagnostic uses the development bank, not held-out tuning cases")
    if jax.default_backend() != "cpu":
        p.error("Use JAX_PLATFORMS=cpu for the registered numerical diagnostic")
    weights, base_sha, base, seen = [], None, None, set()
    for checkpoint in args.checkpoints:
        directory, _, config = configuration(checkpoint)
        if json.loads((directory/"summary.json").read_text())["status"] != "completed":
            raise ValueError("Only completed runs may enter the sensitivity diagnostic")
        metadata = config["motion_residual"]
        base_path = Path(metadata["base_checkpoint"])
        _, _, parent = configuration(base_path)
        origin = validate_origin(directory, config,
            json.loads((directory/"s14_config.json").read_text()), base_path, parent)
        if (digest(Path(latched.__file__)) != metadata["source_sha256"] or
                digest(Path(instantaneous.__file__)) != metadata["instantaneous_source_sha256"]):
            raise ValueError("Current composite implementation differs from training")
        if config["seed"] in seen:
            raise ValueError("Duplicate training seed")
        seen.add(config["seed"])
        this_base = load_base(base_path, args.input)
        if base_sha is None:
            base_sha, base = digest(base_path), this_base
            zero_path = Path(origin["zero_correction_checkpoint"])
            weights.extend([dict(label="legacy_parent", path=base_path, params=base, composition=None),
                dict(label="same_graph_zero_branch", path=zero_path,
                    params=pickle.loads(zero_path.read_bytes()), composition=metadata)])
        elif digest(base_path) != base_sha:
            raise ValueError("All candidates must share the same frozen parent")
        params = pickle.loads(checkpoint.read_bytes())
        critic_context_metadata(config, params)
        weights.append(dict(label=f"trained_s{config['seed']}", path=checkpoint, params=params,
            composition=metadata))
    args.output.mkdir(parents=True, exist_ok=False)
    model = args.output/"model_half_dt.xml"
    unchanged = half_step_model(args.input/"model.xml", model)
    assets = model_assets(model)
    sources = args.output/"sources"
    sources.mkdir()
    hashes = {}
    for module in list(sys.modules.values()):
        file = getattr(module, "__file__", None)
        if file and Path(file).resolve().parent == Path(__file__).resolve().parent and file.endswith(".py"):
            source = Path(file)
            shutil.copyfile(source, sources/source.name)
            hashes[source.name] = digest(source)
    write_json(args.output/"config.json", dict(seeds=seeds, condition="push960", horizon=800,
        original_model_sha256=digest(args.input/"model.xml"), transferred_model_sha256=digest(model),
        reference_sha256=digest(args.input/"reference.npz"), model_assets_sha256=assets,
        timestep=.0005, control_dt=.05, unchanged_physical_arrays=list(unchanged),
        checkpoints={w["label"]:dict(path=str(w["path"].absolute()), sha256=digest(w["path"]),
            composition=w["composition"]) for w in weights}, source_sha256=hashes,
        backend=jax.default_backend(), jax_version=jax.__version__, mujoco_version=mujoco.__version__,
        numpy_version=np.__version__, jax_default_matmul_precision=jax.config.jax_default_matmul_precision,
        jax_enable_x64=jax.config.jax_enable_x64, jax_pmap_shmap_merge=jax.config.jax_pmap_shmap_merge,
        trained_on_finer_model=False, ppo_updates=0,
        purpose="Development numerical sensitivity, not held-out performance or new training gain"))
    rows = []
    for weight in weights:
        if model_assets(model) != assets:
            raise ValueError("Model assets changed during evaluation")
        env = make_env("S07", model, "residual", args.input/"reference.npz", condition="push960",
            pad_shaping=2., height_weight=5.)
        if env.n_substeps != 100 or env.dt != .05:
            raise ValueError("Half integration step must retain the original control period")
        if weight["composition"] is not None:
            env = latched.LatchedMotionResidual(env, base)
        net, _ = runner.initialize_matched(env, 0, .1)
        _, trace = jax.device_get(runner.evaluator(env, net, seeds)(weight["params"]))
        if not all(np.isfinite(v).all() for v in trace.values()):
            raise FloatingPointError("Nonfinite timestep audit")
        row, episodes = runner.summarize(trace, seeds)
        row.update(event_metrics(trace, episodes, "push960"), policy=weight["label"])
        rows.append(row)
        write_json(args.output/f"{weight['label']}_episodes.json", episodes)
        np.savez_compressed(args.output/f"{weight['label']}_preview.npz", **{k:v[:1] for k,v in trace.items()})
        write_csv(args.output/"metrics.csv", rows)
        print(json.dumps(row), flush=True)
    if model_assets(model) != assets:
        raise ValueError("Model assets changed during final evaluation")
    write_json(args.output/"summary.json", dict(status="completed", rows=rows,
        active_control_steps=sum(r["actual_eval_steps"] for r in rows),
        warning="Same control loop, finer physics only; no exact convergence or hardware claim"))


if __name__ == "__main__":
    main()
