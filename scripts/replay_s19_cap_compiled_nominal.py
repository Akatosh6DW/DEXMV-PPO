"""Evaluate the frozen CAP R1 seed 401 nominal curve using the retained compiled MuJoCo model."""
from argparse import ArgumentParser
import fcntl
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
import numpy as np

from audit_oakink_cap_run import audit_trace
from oakink_cap_dynamics import apply_thread_contact_mode
from oakink_cap_env import OakInkCap, mjx_env
from oakink_cap_native import CapNativePhysics
from replay_s19_cap_recorded_controls import CAP, EARLY, ROOT, digest, read, save
from run_s19_cap_development import verify_dataset
from train_oakink_cap import initialize_cap, make_evaluator, summarize


RUN = CAP / "training/recovery_R1_s401"
HISTORY = CAP / "heldout/recovery_R1_s401/nominal"
STEPS = tuple(range(0, 655361, 81920))
SEEDS = list(range(28500, 28564))
GATES = STEPS[:2]
SOURCE_REPORT = ROOT / "docs/experiments/S19/CAP_归档检查点核验_20261206.json"


def check_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"File differs from its recorded digest: {path}")
    return expected


def teacher_reset(model):
    teacher = CAP / "early_development/original/CAP28_video_teacher_dataset"
    dataset = verify_dataset(teacher)
    source = teacher / "step_000000000/trajectories.npz"
    trace_hash = check_hash(source, "b3474f9233e4bd3a0f03eec4f7b60aff5e1771b422d9e5d66c3b143ff5680301")
    with np.load(source, allow_pickle=False) as traces:
        reset = traces["reset_qpos"]
        np.testing.assert_array_equal(reset, np.broadcast_to(reset[:, :1], reset.shape))
    seeds = read(teacher / "run_config.json")["evaluation_seeds"]
    if seeds != list(range(18100, 18132)):
        raise ValueError("Unexpected original teacher seeds")
    actual = reset[:, 0, model.jnt_qposadr[model.actuator_trnid[:, 0]]]
    low, high = model.actuator_ctrlrange.T.astype(np.float32)

    def draw(seed):
        _, key = jax.random.split(jax.random.PRNGKey(seed))
        return jax.random.normal(key, (17,))

    noise = np.asarray(jax.jit(jax.vmap(draw))(jp.asarray(seeds, jp.int32)))
    scale = np.float32(.002)
    estimates = actual.astype(np.float64) - noise.astype(np.float64) * float(scale)
    free = (actual > low) & (actual < high)
    if not np.all(free.any(axis=0)):
        raise ValueError("A reset coordinate is always clipped")
    center = [np.median(estimates[free[:, i], i]) for i in range(17)]
    candidates = np.empty((65, 17), dtype=np.float32)
    candidates[32] = center
    for offset in range(1, 33):
        candidates[32-offset] = np.nextafter(candidates[33-offset], np.float32(-np.inf))
        candidates[32+offset] = np.nextafter(candidates[31+offset], np.float32(np.inf))

    @jax.jit
    def predict(initial, perturbation):
        return jp.clip(initial[:, None, :] + .002 * perturbation[None, :, :], jp.asarray(low), jp.asarray(high))

    same = np.all(np.asarray(predict(jp.asarray(candidates), jp.asarray(noise))) == actual[None, :, :], axis=1)
    # Clipped addition is monotone. Two failing endpoints bracket each unique matching float.
    if np.any(same[0] | same[-1]) or not np.all(same.sum(axis=0) == 1):
        raise ValueError("Original float32 joint inputs are ambiguous")
    initial = candidates[same.argmax(axis=0), np.arange(17)]
    return initial, dict(teacher_seeds=seeds, trace_sha256=trace_hash, dataset_sha256=digest(dataset),
                         recovered_float32=initial.tolist())


class CompiledNominal(OakInkCap):
    """Load materialized data for the original environment's reset, observation and step methods."""

    def __init__(self, compiled, reference, initial, release):
        model = mujoco.MjModel.from_binary_path(str(compiled))
        self._mj_model = model
        self._xml_path = None
        mjx_env.MjxEnv.__init__(self, config_dict.create(
            ctrl_dt=.05, sim_dt=float(model.opt.timestep), action_repeat=1, episode_length=400,
            initial_ctrl=initial.tolist(), impl="native", initial_noise=.002, max_ctrl_delta=.1))
        self.method, self.tactile, self.bound = "residual", True, .15
        self.release_angle = float(release)
        self.pitch = float(model.eq_data[model.equality("thread_pitch").id, 1])
        self.low, self.high = (jp.asarray(arr) for arr in model.actuator_ctrlrange.T)
        joints = model.actuator_trnid[:, 0]
        self.qids, self.dqids = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.turn, self.lift = (model.joint(name).qposadr[0] for name in ("cap_turn", "cap_lift"))
        self.turn_dof = model.joint("cap_turn").dofadr[0]
        self.cap_bid = model.body("oakink_cap").id
        self.tips = np.array([model.geom(f"orca_{finger}_tip_ball_proxy").id
                              for finger in ("thumb", "index", "middle", "ring", "pinky")])
        self.native = CapNativePhysics(model, self.release_angle, self.n_substeps)
        self.initial = jp.asarray(initial)
        with np.load(reference, allow_pickle=False) as packet:
            self.reference_ctrl = jp.asarray(packet["ctrl"])
        data = mujoco.MjData(model)
        data.qpos[self.qids] = initial
        apply_thread_contact_mode(model, data)
        mujoco.mj_forward(model, data)
        self.initial_cap_center = jp.asarray(data.xipos[self.cap_bid])
        self.bottle_rotation = jp.asarray(data.xmat[model.body("oakink_bottle").id].reshape(3, 3))


def prepare():
    if jax.default_backend() != "cpu":
        raise ValueError("The registered CAP evaluator requires CPU")
    proof = read(SOURCE_REPORT)
    check_hash(CAP / "verified_progress.json", proof["published_progress_sha256"])
    config_hash = check_hash(RUN / "run_config.json", proof["source_training_sha256"])
    config = read(RUN / "run_config.json")
    if (config["method"], config["tactile"], config["seed"]) != ("residual", "on", 401):
        raise ValueError("Unexpected CAP training recipe")
    if set(map(int, proof["weights_sha256"])) != set(STEPS):
        raise ValueError("Incomplete frozen checkpoint index")
    release = EARLY / "cap31_release_audit.json"
    release_hash = check_hash(release, "6d260825245901dd240574ecc312227e65773634119fa3f95da33ff7f95e4d5e")
    calibration = read(release)
    nominal = HISTORY / "step_000000000"
    compiled = nominal / "model.mjb"
    model_hash = check_hash(compiled, calibration["cases"]["nominal"]["binary_model_sha256"])
    reference = CAP / "map_R1/recovery_reference.npz"
    ref_hash = check_hash(reference, proof["mapping_reference_sha256"])
    for step in GATES:
        folder = HISTORY / f"step_{step:09d}"
        prior = proof["panels"][str(step)]
        for name, key in (("report.json", "report_sha256"), ("initial_states.npz", "resets_sha256"),
                          ("trajectories.npz", "trace_sha256")):
            check_hash(folder / name, prior[key])
        report = read(folder / "report.json")
        if (report["model_sha256"], report["s19"]["mapping_sha256"], report["seeds"]) != (model_hash, ref_hash, SEEDS):
            raise ValueError(f"Stored CAP bindings differ at {step}")
        for name, checksum in report["sources"].items():
            check_hash(ROOT / "scripts" / name, checksum)
    initial, teacher = teacher_reset(mujoco.MjModel.from_binary_path(str(compiled)))
    env = CompiledNominal(compiled, reference, initial, np.deg2rad(calibration["release_angle_degrees"]))
    net, _ = initialize_cap(env, config["seed"], config["std"])
    settings = dict(seed=config["seed"], evaluation_seeds=SEEDS, steps=STEPS, model_sha256=model_hash,
                    reference_sha256=ref_hash, config_sha256=config_hash, release_evidence_sha256=release_hash,
                    teacher_reset=teacher, weight_sha256=proof["weights_sha256"])
    return env, make_evaluator(env, net, SEEDS), settings


def qualify(step, trace, audit, metrics):
    folder = HISTORY / f"step_{step:09d}"
    with np.load(folder / "initial_states.npz", allow_pickle=False) as resets:
        np.testing.assert_array_equal(resets["seeds"], SEEDS)
        np.testing.assert_array_equal(trace["reset_qpos"][:, 0], resets["qpos"])
    with np.load(folder / "trajectories.npz", allow_pickle=False) as saved:
        if set(saved.files) != set(trace):
            raise ValueError("Incomplete closed-loop trace schema")
        for name in saved.files:
            np.testing.assert_array_equal(saved[name], trace[name][:2], err_msg=f"Trace differs: {step}/{name}")
    report = read(folder / "report.json")
    if audit != report["independent_audit"] or metrics != report["metrics"]:
        raise ValueError(f"Native per-case labels or aggregate metrics differ at {step}")


def run(output, qualify_only):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        env, evaluate, settings = prepare()
        # JSON normalization makes the stored binding identical across restarts.
        settings = json.loads(json.dumps(settings))
        save(output / "bindings.json", settings, freeze=True)
        points = {}
        planned = GATES if qualify_only else STEPS
        with np.load(HISTORY / "step_000000000/initial_states.npz", allow_pickle=False) as first:
            frozen_qpos = first["qpos"]
        for step in planned:
            path = output / f"step_{step:09d}"
            weight = RUN / path.name / "params.pkl"
            expected = check_hash(weight, settings["weight_sha256"][str(step)])
            if path.exists():
                result = read(path / "report.json")
                for name, checksum in result["files_sha256"].items():
                    check_hash(path / name, checksum)
                if (result["step"], result["weight_sha256"], result["bindings_sha256"]) != (step, expected, digest(output / "bindings.json")):
                    raise ValueError(f"Result bindings differ at {path}")
            else:
                with weight.open("rb") as stream:
                    trace = jax.device_get(evaluate(pickle.load(stream)))
                np.testing.assert_array_equal(trace["reset_qpos"][:, 0], frozen_qpos)
                audit = audit_trace(env, trace)
                metrics = summarize(trace)
                if step in GATES:
                    qualify(step, trace, audit, metrics)
                with TemporaryDirectory(dir=output) as tmp:
                    folder = Path(tmp) / "point"
                    folder.mkdir()
                    np.savez_compressed(folder / "trajectories.npz", **{k: v[:2] for k, v in trace.items()})
                    np.savez_compressed(folder / "initial_states.npz", seeds=SEEDS, qpos=trace["reset_qpos"][:, 0])
                    result = dict(step=step, weight_sha256=expected, bindings_sha256=digest(output / "bindings.json"),
                                  historical_gate=step in GATES, preview_fields=len(trace), metrics=metrics,
                                  independent_audit=audit, files_sha256={p.name: digest(p) for p in folder.iterdir()})
                    save(folder / "report.json", result)
                    folder.rename(path)
            points[str(step)] = dict(success=sum(result["independent_audit"]["episodes"]["success"]),
                                     released=sum(result["independent_audit"]["episodes"]["released"]),
                                     cases=len(SEEDS), report_sha256=digest(path / "report.json"))
            print(step, points[str(step)], flush=True)
        save(output / ("qualification.json" if qualify_only else "complete.json"),
             dict(points=points, method="recovery_R1", condition="nominal", training_seed=401,
                  scope="Compiled-model replay using frozen weights and a separate output directory."), freeze=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualify-only", action="store_true")
    args = parser.parse_args()
    run(args.output, args.qualify_only)
