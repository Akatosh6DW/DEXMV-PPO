"""Frozen-policy long-horizon transfer to a finer integration timestep."""

import argparse
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import jax
import mujoco
import numpy as np

from run_s14_job import event_metrics, make_env, runner
from run_s14_phase_guard import load_base
from s13_runtime import digest, write_csv, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--trained", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--eval-start", type=int, default=140000)
    p.add_argument("--eval-count", type=int, default=16)
    args = p.parse_args()
    weights = [(label, path, load_base(path, args.input)) for label, path in
               (("initial", args.initial), ("trained", args.trained))]
    before = mujoco.MjModel.from_xml_path(str(args.input/"model.xml"))
    if before.opt.timestep != .001 or before.opt.noslip_iterations != 3:
        p.error("Expected the audited contact-v2 model")
    args.output.mkdir(parents=True, exist_ok=False)
    tree = ET.parse(args.input/"model.xml")
    tree.getroot().find("option").set("timestep", "0.0005")
    model = args.output/"model_half_dt.xml"
    tree.write(model, encoding="utf-8")
    after = mujoco.MjModel.from_xml_path(str(model))
    for field in ("geom_friction", "geom_solref", "geom_solimp", "geom_size", "geom_pos",
                  "geom_quat", "body_mass", "body_inertia", "actuator_gainprm", "actuator_biasprm"):
        np.testing.assert_array_equal(getattr(before, field), getattr(after, field))
    seeds = list(range(args.eval_start, args.eval_start+args.eval_count))
    write_json(args.output/"config.json", dict(seeds=seeds, condition="push960", horizon=800,
        original_model_sha256=digest(args.input/"model.xml"), transferred_model_sha256=digest(model),
        reference_sha256=digest(args.input/"reference.npz"), timestep=.0005, control_dt=.05,
        checkpoints={label:dict(path=str(path.resolve()), sha256=digest(path)) for label,path,_ in weights},
        trained_on_finer_model=False, ppo_updates=0,
        purpose="Long-horizon numerical sensitivity, NOT new training improvement"))
    shutil.copyfile(Path(__file__), args.output/Path(__file__).name)
    rows = []
    for label, path, params in weights:
        env = make_env("S07", model, "residual", args.input/"reference.npz", condition="push960",
                       pad_shaping=2., height_weight=5.)
        assert env.n_substeps == 100 and env.dt == .05
        net, _ = runner.initialize_matched(env, 0, .1)
        _, trace = jax.device_get(runner.evaluator(env, net, seeds)(params))
        if not all(np.isfinite(x).all() for x in trace.values()):
            raise FloatingPointError("Nonfinite timestep audit")
        row, episodes = runner.summarize(trace, seeds)
        row.update(event_metrics(trace, episodes, "push960"), policy=label)
        rows.append(row)
        write_json(args.output/f"{label}_episodes.json", episodes)
        np.savez_compressed(args.output/f"{label}_preview.npz", **{k:v[:1] for k,v in trace.items()})
        write_csv(args.output/"metrics.csv", rows)
        print(row, flush=True)
    write_json(args.output/"summary.json", dict(status="completed", rows=rows,
        active_control_steps=sum(r["actual_eval_steps"] for r in rows),
        warning="New-model evaluation only; no claim of hardware or exact trajectory convergence"))


if __name__ == "__main__":
    main()
