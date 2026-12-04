"""Held-out S15 evaluation gated on completion and immutable checkpoint hashes."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from run_s15_registered import OUT, ROOT, digest, load_frozen, validate_completed


def checkpoint_steps(stage):
    if stage == "base":
        return [0, 10240, 20480, 40960, 81920, 163840]
    if stage == "adapt":
        return [0, 20480, 40960, 61440]
    raise ValueError("Unknown registered stage")


def test_seeds(start, count):
    if start != 162000 or count != 64:
        raise ValueError("Require all 64 registered held-out cases")
    return list(range(start, start+count))


def freeze_evaluation():
    manifest = load_frozen()
    paths = {ROOT/"scripts/evaluate_s15_registered.py", ROOT/"scripts/evaluate_s15.py",
             ROOT/"scripts/s15_disturbances.py", ROOT/"scripts/s15_parallel_native.py",
             OUT/"protocol.json"}
    for name, job in manifest["jobs"].items():
        directory = OUT/name
        validate_completed(directory, job)
        paths.update((directory/"run_config.json", directory/"summary.json"))
        paths.update(directory/f"step_{step:09d}"/"params.pkl" for step in checkpoint_steps(job["stage"]))
    result = dict(frozen_at=datetime.now(timezone.utc).isoformat(),
        scope="all training finished before any registered held-out evaluation",
        hashes={str(p.relative_to(ROOT)):digest(p) for p in sorted(paths)})
    with (OUT/"evaluation_lock.json").open("x") as stream:
        json.dump(result, stream, indent=2)
    (OUT/"evaluation_lock.sha256").write_text(digest(OUT/"evaluation_lock.json")+"\n")
    return result


def locked_evaluation():
    manifest = load_frozen()
    path = OUT/"evaluation_lock.json"
    if digest(path) != (OUT/"evaluation_lock.sha256").read_text().strip():
        raise ValueError("Evaluation lock changed")
    lock = json.loads(path.read_text())
    for name, expected in lock["hashes"].items():
        if digest(ROOT/name) != expected:
            raise ValueError("Registered evaluation source or weight changed: "+name)
    return manifest, digest(path)


def curves(name, job, lock_sha, native_workers=1):
    import evaluate_s15 as engine
    from s15_parallel_native import parallel_evaluator

    original_seeds, original_write, argv = engine.development_seeds, engine.write_json, sys.argv
    original_evaluator = engine.evaluator

    def write(path, value):
        if path.name == "config.json":
            value = dict(value, scope="registered held-out; all training completed before evaluation",
                evaluation_lock_sha256=lock_sha, registered_job=name,
                native_workers=native_workers,
                registered_evaluator_sha256=digest(Path(__file__)))
        original_write(path, value)

    engine.development_seeds, engine.write_json = test_seeds, write
    if native_workers > 1:
        engine.evaluator = lambda env, net, seeds: parallel_evaluator(
            original_evaluator, env, net, seeds, native_workers)
    sys.argv = [str(Path(engine.__file__)), "--run", str(OUT/name), "--steps",
        *map(str, checkpoint_steps(job["stage"])), "--eval-start", "162000", "--eval-count", "64",
        "--output", str(OUT/"heldout"/name)]
    try:
        engine.main()
    finally:
        engine.development_seeds, engine.write_json, sys.argv = original_seeds, original_write, argv
        engine.evaluator = original_evaluator


def transfer(name, job, lock_sha, native_workers=1):
    import pickle
    import jax
    import numpy as np
    from s15_controllers import INITIALIZE, DisturbanceCorrection, evaluator, load_parent, make_env, runner
    from s15_disturbances import SCHEDULES, ScheduledDisturbance, multi_event_metrics
    from s15_parallel_native import parallel_evaluator
    from s13_runtime import write_csv, write_json

    directory = OUT/name
    cfg = json.loads((directory/"run_config.json").read_text())
    inp, checkpoint = Path(cfg["input"]), directory/f"step_{job['steps'][-1]:09d}/params.pkl"
    params = pickle.loads(checkpoint.read_bytes())
    arm = "residual" if job["method"] == "residual" else "pure"
    env = ScheduledDisturbance(make_env("S07", inp/"model.xml", arm, inp/"reference.npz",
        pad_shaping=cfg["pad_shaping"], height_weight=cfg["height_weight"]), "triple6")
    if job["stage"] == "adapt":
        parent_path = Path(cfg["s15"]["parent_checkpoint"])
        if digest(parent_path) != cfg["s15"]["parent_sha256"]:
            raise ValueError("Changed frozen parent")
        parent, _ = load_parent(parent_path, inp, job["method"])
        env = DisturbanceCorrection(env, parent)
    net, _ = INITIALIZE(env, 0, .1)
    seeds = test_seeds(162000, 64)
    output = OUT/"heldout_transfer"/name
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"config.json", dict(registered_job=name, evaluation_lock_sha256=lock_sha,
        run=str(directory), checkpoint=str(checkpoint), input_config_sha256=digest(directory/"run_config.json"),
        checkpoint_sha256=digest(checkpoint), seeds=seeds, schedule="triple6", pulses=SCHEDULES["triple6"],
        backend=jax.default_backend(), jax_default_matmul_precision=jax.config.jax_default_matmul_precision,
        jax_pmap_shmap_merge=jax.config.jax_pmap_shmap_merge, training_updates=0,
        native_workers=native_workers,
        scope="registered secondary transfer test; no model selection"))
    evaluate = (parallel_evaluator(evaluator, env, net, seeds, native_workers) if native_workers > 1
                else evaluator(env, net, seeds))
    initial, trace = jax.device_get(evaluate(params))
    if not np.isfinite(initial).all() or not all(np.isfinite(v).all() for v in trace.values()):
        raise FloatingPointError("Nonfinite held-out transfer")
    row, episodes = runner.summarize(trace, seeds)
    row.update(multi_event_metrics(trace, episodes, SCHEDULES["triple6"]))
    write_json(output/"episodes.json", episodes)
    np.savez_compressed(output/"trajectories.npz", **trace)
    np.savez_compressed(output/"initial_states.npz", qpos=initial, seeds=seeds)
    write_csv(output/"metrics.csv", [row])
    write_json(output/"summary.json", dict(status="completed", rows=[row], training_updates=0))
    print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--freeze", action="store_true")
    modes.add_argument("--job")
    parser.add_argument("--task", choices=("curves", "transfer"), default="curves")
    parser.add_argument("--native-workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    if args.freeze:
        print(json.dumps(freeze_evaluation()), flush=True)
        return
    manifest, lock_sha = locked_evaluation()
    if args.job not in manifest["jobs"]:
        parser.error("Unknown registered job")
    import jax
    if (jax.default_backend() != "cpu" or jax.config.jax_default_matmul_precision != "highest"
            or jax.config.jax_pmap_shmap_merge):
        parser.error("Require registered CPU/highest precision/pmap_shmap_merge=false")
    (curves if args.task == "curves" else transfer)(args.job, manifest["jobs"][args.job], lock_sha,
                                                    args.native_workers)


if __name__ == "__main__":
    main()
