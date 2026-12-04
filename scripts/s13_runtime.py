"""Frozen S07/S08 controllers, explicit branch snapshots and cost accounting.

S13 changes experimental orchestration, not the historical rewards or controls.
Snapshot pickle files are local trusted experiment artifacts, never remote input.
"""

import copy
import csv
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Aero-Hand/sim_rl/mujoco_playground"))

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from orca_s07_env import OrcaS07Grasp
from orca_s08_env import OrcaS08Grasp
from orca_residual_controls import load_reference
from train_orca_matched import initialize_matched

OUT = ROOT / "artifacts/orca_benchmark_suite/S13"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n")


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows to write")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def model_bytes(model):
    buffer = np.empty(mujoco.mj_sizeModel(model), np.uint8)
    mujoco.mj_saveModel(model, buffer=buffer)
    return buffer.tobytes()


def host(tree):
    return jax.tree_util.tree_map(lambda a: np.asarray(a).copy(), jax.device_get(tree))


class Runtime:
    def __init__(self, task, method="residual", *, friction=1., mass=1., push=0., seed=None):
        if task not in ("S07", "S08") or method not in ("bc", "guided", "residual", "reference"):
            raise ValueError("Unknown task/controller")
        self.task, self.method = task, method
        self.seed = seed if seed is not None else (7101 if task == "S07" else 8501)
        folder = ROOT / "artifacts/orca_benchmark_suite" / task
        selected = json.loads((folder / "selection.json").read_text())["selected"]
        self.checkpoint = None
        if method != "reference":
            entry = selected[f"{method}_s{self.seed}"]
            self.checkpoint = Path(entry["checkpoint"])
            if digest(self.checkpoint) != entry["sha256"]:
                raise ValueError("Checkpoint differs from frozen selection")
        cls = OrcaS07Grasp if task == "S07" else OrcaS08Grasp
        self.env = cls(folder/"inputs/model.xml", "residual" if method == "residual" else "pure",
                       folder/"inputs/reference.npz", pad_shaping=2., height_weight=5.)
        env, model = self.env, self.env.mj_model
        self.condition = dict(friction=float(friction), mass=float(mass), push=float(push),
                              push_start_sec=10., push_end_sec=10.2)
        model.geom_friction[model.geom_contype != 0, 0] *= friction
        bid = model.body("cube").id
        model.body_mass[bid] *= mass
        model.body_inertia[bid] *= mass
        mujoco.mj_setConst(model, mujoco.MjData(model))
        env.settings["push_force"] = float(push)
        self.reset_fn, self.step_fn = jax.jit(env.reset), jax.jit(env.step)
        net, params = initialize_matched(env, self.seed, .1)
        if self.checkpoint:
            params = pickle.loads(self.checkpoint.read_bytes())
        self.params = params
        self.mean_fn = jax.jit(lambda obs: net.policy_network.apply(params[0], params[1], obs)[:17])
        teacher, _ = load_reference(folder/"inputs/reference.npz", env._lowers, env._uppers,
            env._config.initial_ctrl, env.dt, 800, env._config.max_ctrl_delta)
        self.teacher = jp.asarray(teacher)
        self.reference_fn = jax.jit(lambda step: env.ctrl_to_action(self.teacher[jp.minimum(step,799)]))
        self.target_fn = jax.jit(self._target)
        self.count = 0
        start = time.perf_counter()
        state = self.reset_fn(jax.random.PRNGKey(131000))
        action = self.action(state)
        self.step_fn.lower(state, action).compile()
        self.target_fn(state, action).block_until_ready()
        self.compile_sec = time.perf_counter()-start
        self.model_blob = model_bytes(model)
        self.identity = dict(task=task, method=method, train_seed=self.seed, condition=self.condition,
            checkpoint_sha256=None if self.checkpoint is None else digest(self.checkpoint),
            reference_sha256=digest(folder/"inputs/reference.npz"),
            model_sha256=digest(folder/"inputs/model.xml"),
            compiled_model_sha256=hashlib.sha256(self.model_blob).hexdigest(),
            actor_dim=123, critic_dim=140, control_dt=env.dt, physics_dt=float(model.opt.timestep),
            substeps=env.n_substeps, history_len=env._config.history_len,
            residual_bound=env.residual_bound, max_ctrl_delta=env._config.max_ctrl_delta)
        assert env.n_substeps == 10 and np.isclose(env.dt, .05)

    def _target(self, state, action):
        e = self.env
        if e.arm == "residual":
            desired = jp.clip(e.next_base(state.info["step"])+e.residual_bound*jp.clip(action,-1,1),
                              e._lowers,e._uppers)
            # Match both affine conversions in the inherited implementation.
            action = e.ctrl_to_action(desired)
        desired = e._lowers+(jp.clip(action,-1,1)+1)*.5*(e._uppers-e._lowers)
        return jp.clip(desired,state.data.ctrl-e._config.max_ctrl_delta,state.data.ctrl+e._config.max_ctrl_delta)

    def reset(self, seed):
        return self.reset_fn(jax.random.PRNGKey(seed))

    def action(self, state, std=0., rng=None):
        if self.method == "reference":
            return self.reference_fn(state.info["step"])
        mean = self.mean_fn(state.obs)
        if std:
            mean = mean + jp.asarray(rng.normal(0,std,17), dtype=jp.float32)
        return jp.tanh(mean)

    def step(self, state, action):
        if bool(state.done):
            raise ValueError("Never step an already terminated episode")
        nxt = self.step_fn(state, action)
        nxt.reward.block_until_ready()
        self.count += 1
        return nxt

    def row(self, state):
        e = self.env
        m = state.metrics
        return dict(step=int(state.info["step"]), time=float(state.info["step"])*e.dt,
            reward=float(state.reward), valid=bool(m["pad_hold_sec"]>0),
            hold=float(m["pad_hold_sec"]), z=float(m["cube_z"]),
            height_loss=float(state.info["cube_spawn_pos"][2]-m["cube_z"]),
            speed=float(np.linalg.norm(np.asarray(e._cube_vel(state.data)))),
            pair=bool(m["pad_pair"]), penetration=float(m["substep_penetration"]),
            forbidden=bool(m["substep_forbidden"]), force=float(m["substep_force_peak"]),
            dropped=bool(state.done), contact_count=float(m["contact_count"]))

    def snapshot(self, state, rng):
        return dict(schema=1, identity=copy.deepcopy(self.identity), model=self.model_blob,
            state=host(state), sampling_rng=copy.deepcopy(rng.bit_generator.state),
            settings=copy.deepcopy(self.env.settings),
            native_cache={key:getattr(self.env.native,key).copy() for key in
                          ("audit","pad_audit","loads") if hasattr(self.env.native,key)},
            scope="entire JAX state tree: integration words, task info, RNG, tactile/obs history, previous actions and ctrl; full compiled MJB")

    def restore(self, snapshot):
        if snapshot["identity"] != self.identity or snapshot["settings"] != self.env.settings:
            raise ValueError("Snapshot belongs to another controller or exogenous condition")
        model = self.env.mj_model
        if model_bytes(model) != snapshot["model"]:
            saved = mujoco.MjModel.from_binary_path("snapshot.mjb", assets={"snapshot.mjb":snapshot["model"]})
            for name in dir(saved):
                if name.startswith("_"):
                    continue
                value = getattr(saved,name)
                if isinstance(value,np.ndarray):
                    np.copyto(getattr(model,name),value)
            for name in dir(saved.opt):
                if name.startswith("_"):
                    continue
                value = getattr(saved.opt,name)
                if isinstance(value,np.ndarray):
                    np.copyto(getattr(model.opt,name),value)
                elif isinstance(value,(float,int)):
                    setattr(model.opt,name,value)
            if model_bytes(model) != snapshot["model"]:
                raise ValueError("Model snapshot restoration incomplete")
        for name,value in snapshot["native_cache"].items():
            getattr(self.env.native,name)[:] = value
        rng = np.random.default_rng()
        rng.bit_generator.state = copy.deepcopy(snapshot["sampling_rng"])
        return jax.tree_util.tree_map(jp.asarray,snapshot["state"]), rng


def episode(runtime, seed, std=0., sampling_seed=None, stop=800, capture_steps=()):
    rng = np.random.default_rng(seed+1900000 if sampling_seed is None else sampling_seed)
    state = runtime.reset(seed)
    rows, captures, energy, saturation, motion = [], {}, [], [], []
    started, before = time.perf_counter(), runtime.count
    for i in range(stop):
        if i in capture_steps:
            captures[i] = runtime.snapshot(state, rng)
        deterministic = runtime.action(state)
        sampled = runtime.action(state,std,rng) if std else deterministic
        target = np.asarray(runtime.target_fn(state,sampled))
        det_target = np.asarray(runtime.target_fn(state,deterministic))
        energy.append(float(np.sum((target-det_target)**2)))
        saturation.append(float(np.mean((np.abs(target-np.asarray(state.data.ctrl)) >= .1-1e-6) |
            (target <= np.asarray(runtime.env._lowers)+1e-6) | (target >= np.asarray(runtime.env._uppers)-1e-6))))
        nxt = runtime.step(state,sampled)
        np.testing.assert_allclose(target,nxt.data.ctrl,atol=2e-7,rtol=0)
        motion.append(float(np.linalg.norm(np.asarray(nxt.data.qpos)[np.asarray(runtime.env._hand_qids)]-
            np.asarray(state.data.qpos)[np.asarray(runtime.env._hand_qids)])))
        state = nxt
        item = runtime.row(state)
        item.update(target_noise_energy=energy[-1], target_saturation=saturation[-1],
                    joint_motion=motion[-1],
                    applied_push=float(np.linalg.norm(np.asarray(state.info["applied_push"]))),
                    residual_norm=float(np.linalg.norm(np.asarray(target)-np.asarray(
                        runtime.env.next_base(state.info["step"]-1)))) if runtime.method=="residual" else None)
        rows.append(item)
        if bool(state.done):
            break
    elapsed = time.perf_counter()-started
    released = [r for r in rows if r["time"] >= 3.]
    success = max(r["hold"] for r in rows)>=30 and rows[-1]["valid"] and not any(
        r["forbidden"] or r["penetration"]>.003 for r in released)
    # Result step 201 is the end of the first forced interval [10, 10.05].
    event = [r for r in rows if 201<=r["step"]<=204]
    after = [r for r in rows if r["step"]>=205]
    recovered, recovery = False, None
    for i,r in enumerate(after):
        if r["time"]-runtime.env.dt-10.2>3+1e-6:
            break
        if len(after[i:i+40])==40 and all(x["valid"] for x in after[i:i+40]):
            recovered,recovery = True,max(0.,r["time"]-runtime.env.dt-10.2)
            break
    metrics = dict(task=runtime.task,method=runtime.method,train_seed=runtime.seed,
        eval_seed=seed,split="development",std=std,**runtime.condition,
        nominal_success=bool(success),episode_success=bool(success),
        pre_event_valid=any(r["step"]==200 and r["valid"] for r in rows),
        maintained=bool(len(event)==4 and all(r["valid"] for r in event)),
        post_event_success=recovered,
        recovered=bool(recovered and any(not r["valid"] for r in event)),
        recovery_scope="within-policy diagnostic, NOT common-failed-snapshot comparison",
        recovery_time_s=recovery,dropped=rows[-1]["dropped"],
        termination_reason="drop" if rows[-1]["dropped"] else "horizon",
        best_hold_sec=max(r["hold"] for r in rows),final_hold_sec=rows[-1]["hold"],
        effective_target_noise_energy=float(np.mean(energy)),target_saturation_rate=float(np.mean(saturation)),
        joint_motion_mean=float(np.mean(motion)),max_penetration=max(r["penetration"] for r in rows),
        eval_control_steps=runtime.count-before,physics_substeps=(runtime.count-before)*10,
        wall_time_s=elapsed,return_sum=sum(r["reward"] for r in rows))
    return metrics, rows, captures
