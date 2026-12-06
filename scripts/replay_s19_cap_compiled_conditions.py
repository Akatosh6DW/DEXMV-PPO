"""Replay the registered CAP R1 perturbation endpoints and reference-only controls for seed 401."""
from argparse import ArgumentParser
import fcntl
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import jax
import numpy as np

from audit_oakink_cap_run import audit_trace
from oakink_cap_protocol import scenarios
from replay_s19_cap_compiled_nominal import (
    CAP, EARLY, HISTORY, ROOT, RUN, SEEDS, STEPS, CompiledNominal, check_hash, digest, read, save,
)
from replay_s19_cap_recorded_controls import JOB
from train_oakink_cap import initialize_cap, make_evaluator, summarize


def run_point(env, config, weight, seeds):
    net, params = initialize_cap(env, config["seed"], config["std"])
    if weight is not None:
        with weight.open("rb") as stream:
            params = pickle.load(stream)
    trace = jax.device_get(make_evaluator(env, net, seeds)(params))
    if weight is None:
        np.testing.assert_array_equal(trace["requested_residual"], 0.)
    return trace, audit_trace(env, trace), summarize(trace)


def scenario_gate(scene, overrides, frozen, initial, mapping, release):
    job = CAP / "early_development/recovery" / JOB
    config = read(job / "run_config.json")
    early = EARLY / "recovery" / JOB / scene
    binary = early / "policy/model.mjb"
    evidence = frozen["cases"][scene]
    check_hash(binary, evidence["binary_model_sha256"])
    env = CompiledNominal(binary, mapping, initial, release)
    params = job / f"step_{config['steps']:09d}/params.pkl"
    check_hash(params, evidence["paired"]["recovery"]["checkpoint_sha256"])
    checks = {}
    for name, weight in (("policy", params), ("video", None)):
        folder = early / name
        report = read(folder / "report.json")
        baseline = None if weight is not None else "video"
        expected = dict(scenario=scene, overrides=overrides, seeds=frozen["seeds"], baseline=baseline,
                        model_sha256=digest(binary), model_source_sha256=frozen["model_source_sha256"],
                        checkpoint_sha256=digest(weight) if weight is not None else None)
        if any(report[key] != value for key, value in expected.items()) or not report["development"]:
            raise ValueError(f"CAP31 smoke bindings differ: {scene}/{name}")
        if report["s19"]["mapping_sha256"] != digest(mapping):
            raise ValueError("Historical CAP31 mapping differs")
        for source, checksum in report["sources"].items():
            check_hash(ROOT / "scripts" / source, checksum)
        check_hash(folder / "trajectories.npz", report["trace_sha256"])
        if weight is not None and report["trace_sha256"] != evidence["paired"]["recovery"]["trace_sha256"]:
            raise ValueError(f"Frozen CAP31 policy trace changed at {scene}")
        trace, audit, metrics = run_point(env, config, weight, frozen["seeds"])
        with np.load(folder / "trajectories.npz", allow_pickle=False) as saved:
            if set(saved.files) != set(trace):
                raise ValueError("Missing CAP31 preview fields")
            for key in saved.files:
                np.testing.assert_array_equal(saved[key], trace[key], err_msg=f"{scene}/{name}/{key}")
        if report["independent_audit"] != audit or report["metrics"] != metrics:
            raise ValueError(f"Historical CAP31 audit differs at {scene}/{name}")
        checks[name] = dict(report_sha256=digest(folder / "report.json"), **expected,
                            fields=len(trace), frames=int(trace["active"].size))
    return env, checks


def formal_point(output, env, config, weight, scene, name, bindings, resets):
    dest = output / scene / name
    weight_sha = digest(weight) if weight is not None else None
    if not dest.is_dir():
        trace, audit, metrics = run_point(env, config, weight, SEEDS)
        np.testing.assert_array_equal(trace["reset_qpos"][:, 0], resets)
        dest.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            point = Path(tmp) / "point"
            point.mkdir()
            np.savez_compressed(point / "trajectories.npz", **{k: v[:2] for k, v in trace.items()})
            np.savez_compressed(point / "initial_states.npz", seeds=SEEDS, qpos=resets)
            result = dict(train_seed=config["seed"], train_step=STEPS[-1] if weight is not None else 0,
                          scope=name, scenario=scene, overrides=scenarios()[scene], seeds=SEEDS,
                          weight_sha256=weight_sha, bindings_sha256=bindings, independent_audit=audit,
                          metrics=metrics, files_sha256={p.name:digest(p) for p in point.iterdir()})
            save(point / "report.json", result)
            point.rename(dest)
    record = read(dest / "report.json")
    if (record["seeds"], record["scenario"], record["scope"], record["bindings_sha256"],
            record["weight_sha256"]) != (SEEDS, scene, name, bindings, weight_sha):
        raise ValueError(f"Existing endpoint belongs to another CAP binding: {dest}")
    for filename, checksum in record["files_sha256"].items():
        check_hash(dest / filename, checksum)
    return dict(cases=len(SEEDS), success=sum(record["independent_audit"]["episodes"]["success"]),
                released=sum(record["independent_audit"]["episodes"]["released"]), report_sha256=digest(dest / "report.json"))


def run(nominal, output):
    if jax.default_backend() != "cpu":
        raise ValueError("CAP31 and F01 require CPU evaluation")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding_path = nominal / "bindings.json"
        bindings = read(binding_path)
        completed = read(nominal / "complete.json")
        if (completed["training_seed"] != 401 or completed["condition"] != "nominal"
                or sorted(map(int, completed["points"])) != list(STEPS)):
            raise ValueError("Nominal nine-point curve incomplete")
        for step, point in completed["points"].items():
            prior = nominal / f"step_{int(step):09d}/report.json"
            check_hash(prior, point["report_sha256"])
            if read(prior)["bindings_sha256"] != digest(binding_path):
                raise ValueError("Nominal source binding changed")
        release_evidence = EARLY / "cap31_release_audit.json"
        check_hash(release_evidence, bindings["release_evidence_sha256"])
        frozen = read(release_evidence)
        if set(frozen["cases"]) != set(scenarios()) or frozen["seeds"] != [19020, 19021]:
            raise ValueError("CAP31 scenario inventory differs")
        reference = CAP / "map_R1/recovery_reference.npz"
        check_hash(reference, bindings["reference_sha256"])
        initial = np.asarray(bindings["teacher_reset"]["recovered_float32"], dtype=np.float32)
        release = float(np.deg2rad(frozen["release_angle_degrees"]))
        envs, gates = {}, {}
        for scene, overrides in scenarios().items():
            envs[scene], gates[scene] = scenario_gate(scene, overrides, frozen, initial, reference, release)
            print("Qualified", scene, flush=True)
        save(output / "qualification.json", gates, freeze=True)
        check_hash(RUN / "run_config.json", bindings["config_sha256"])
        config = read(RUN / "run_config.json")
        final = RUN / f"step_{STEPS[-1]:09d}/params.pkl"
        check_hash(final, bindings["weight_sha256"][str(STEPS[-1])])
        with np.load(HISTORY / "step_000000000/initial_states.npz", allow_pickle=False) as first:
            np.testing.assert_array_equal(first["seeds"], SEEDS)
            resets = first["qpos"]
        save(output / "bindings.json", dict(nominal_sha256=digest(nominal / "complete.json"),
             original_bindings_sha256=digest(binding_path), qualification_sha256=digest(output / "qualification.json"),
             checkpoint_sha256=digest(final), reference_sha256=digest(reference), training_seed=401,
             seeds=SEEDS, scenarios=scenarios()), freeze=True)
        signature = digest(output / "bindings.json")
        points = {}
        for scene, env in envs.items():
            for name, weight in (("reference_R1", None), ("recovery_R1_final", final)):
                if scene == "nominal" and weight is not None:
                    continue
                key = f"{scene}/{name}"
                points[key] = formal_point(output, env, config, weight, scene, name, signature, resets)
                print(key, points[key], flush=True)
        save(output / "complete.json", dict(training_seed=401, panels=points), freeze=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--nominal", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.nominal, args.output)
