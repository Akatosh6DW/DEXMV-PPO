"""Small S18 transfer check on the original DexMV-derived S07 sequence."""

import argparse
import csv
import json
from pathlib import Path
import pickle

import jax
import mujoco
import numpy as np

from probe_s18_retarget import ROOT
from run_s14_job import event_metrics, make_env, runner
from s13_runtime import digest, write_csv, write_json
from s15_controllers import INITIALIZE, evaluator, zero_mean_copy


SEEDS = tuple(range(183000, 183004))
PARENT = ROOT.parent / "S15/F01_registered/base_residual_s16011"
CHECKPOINT = PARENT / "step_000163840/params.pkl"
SPECS = (("original", 0.), ("less_calibration", -.02), ("more_calibration", .02))
CONDITIONS = (("nominal", 0.), ("push960", 0.), ("push960", .04))


def make_candidates(directory, inputs):
    source = inputs / "reference.npz"
    with np.load(source, allow_pickle=False) as bank:
        packet = {name: bank[name] for name in bank.files}
    if int(packet["source_sequence"]) != 96:
        raise ValueError("Unexpected source demonstration")
    model = mujoco.MjModel.from_xml_path(str(inputs / "model.xml"))
    low, high = model.actuator_ctrlrange.T
    original = packet["ctrl"]
    ramp = (packet["time"] / packet["time"][-1])[:, None]
    direction = np.zeros(model.nu)
    known_delta = packet["refinement_delta"]
    direction[packet["refinement_actuators"]] = known_delta / np.max(np.abs(known_delta))
    result = {}
    for name, delta in SPECS:
        if delta == 0.:
            result[name] = source
            continue
        candidate = np.clip(original + delta * ramp * direction, low, high)
        np.testing.assert_array_equal(candidate[0], original[0])
        if np.max(np.abs(candidate - original)) > abs(delta) + 1e-10:
            raise ValueError("Candidate escaped its calibration budget")
        path = directory / f"{name}.npz"
        np.savez_compressed(path, **(packet | {"ctrl": candidate}))
        result[name] = path
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run = json.loads((PARENT / "run_config.json").read_text())
    inputs = Path(run["input"])
    if digest(inputs / "model.xml") != run["model_sha256"] or digest(inputs / "reference.npz") != run["reference_sha256"]:
        raise ValueError("S07 does not match the frozen source checkpoint")
    protocol_path = args.output / "protocol.json"
    if args.resume:
        if (args.output / "summary.json").exists():
            parser.error("Use resume only for an unfinished run")
        saved = json.loads(protocol_path.read_text())
        refs = {name: Path(saved["cases"][name]["path"]) for name, _ in SPECS}
    else:
        args.output.mkdir(parents=True)
        refs = make_candidates(args.output, inputs)
    protocol = dict(source_sequence=96, seeds=SEEDS,
               cases={name: dict(path=str(path), sha256=digest(path)) for name, path in refs.items()},
               source_model_sha256=run["model_sha256"], frozen_ppo_sha256=digest(CHECKPOINT),
               conditions=CONDITIONS, training_updates=0)
    if args.resume:
        if saved != json.loads(json.dumps(protocol)):
            raise ValueError("Source, candidate, or experiment protocol changed")
    else:
        write_json(protocol_path, protocol)
    with CHECKPOINT.open("rb") as stream:
        frozen = pickle.load(stream)
    rows = []
    metrics = args.output / "metrics.csv"
    if args.resume and metrics.exists():
        with metrics.open() as stream:
            rows = [dict(candidate=row["candidate"], condition=row["condition"], bound=float(row["bound"]),
                         episodes=int(row["episodes"]), success30=int(row["success30"]),
                         sustained=int(row["sustained"]), forbidden=int(row["forbidden"]),
                         max_requested_rad=float(row["max_requested_rad"])) for row in csv.DictReader(stream)]
    completed = {(row["candidate"], row["condition"], row["bound"]) for row in rows}
    for name, ref in refs.items():
        for condition, bound in CONDITIONS:
            if (name, condition, bound) in completed:
                continue
            env = make_env("S07", inputs / "model.xml", "residual", ref, condition=condition,
                           residual_bound=bound if bound else .04, pad_shaping=run["pad_shaping"],
                           height_weight=run["height_weight"])
            net, _ = INITIALIZE(env, 0, .1)
            params = frozen if bound else zero_mean_copy(frozen)
            _, trace = jax.device_get(evaluator(env, net, SEEDS)(params))
            commanded = float(np.max(np.abs(trace["requested_residual"])))
            if commanded > bound + 1e-7:
                raise ValueError("Residual limit exceeded")
            _, episodes = runner.summarize(trace, SEEDS)
            if condition != "nominal":
                event_metrics(trace, episodes, condition)
            count = sum(x["success30"] for x in episodes)
            sustained = sum(x.get("clean_sustained_post_event_success", False) for x in episodes)
            row = dict(candidate=name, condition=condition, bound=bound, episodes=len(episodes),
                       success30=count, sustained=sustained, max_requested_rad=commanded,
                       forbidden=sum(x["forbidden"] for x in episodes))
            rows.append(row)
            write_json(args.output / f"{name}_{condition}_{bound:.2f}.json", episodes)
            write_csv(metrics, rows)
            print(row, flush=True)
    write_json(args.output / "summary.json", dict(rows=rows, training_updates=0, source_sequence=96))


if __name__ == "__main__":
    main()
