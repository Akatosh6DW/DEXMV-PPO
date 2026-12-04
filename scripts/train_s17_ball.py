"""Train matched S17 Orca ball policies using the existing Brax PPO stack."""

from argparse import ArgumentParser
import csv
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import pickle
import sys
from threading import RLock
import time

from s17_ball import BallGrasp, DT, END_SEC, FRICTION, OUT, PHASE_OBS_COLUMN, RESIDUAL_BOUND
from probe_s17_ball import load_plan, replay, save_json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"Aero-Hand/sim_rl/mujoco_playground"))

from brax.training.agents.ppo import networks, train
from flax import struct
import jax
import jax.numpy as jp
from ml_collections import config_dict
from mujoco_playground._src import mjx_env, wrapper
import numpy as np

from orca_native_physics import NativePhysics
from s12_physics_pool import PhysicsPool
from s17_ball_worker import BallWorker
from train_orca_comparison import initialize, network_factory
from train_orca_matched import fit_matched_bc

EPISODE_STEPS = round(END_SEC/DT)
@struct.dataclass
class BallData:
    words: object
    state: object
    privileged: object
    center: object
    reward: object
    done: object


class NativeBallPhysics(NativePhysics):
    def __init__(self, config, workers):
        self.worker = BallWorker(config)
        self.model = self.worker.sim.model
        self.lock = RLock()
        self.pool = PhysicsPool(config, workers, Path(__file__).with_name("s17_ball_worker.py")) if workers else None
        example = self.single("reset", np.array([0], np.uint32))
        self.output_spec = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), example)

    def single(self, mode, *arrays):
        return BallData(**self.worker.single(mode, *arrays))

    def batched(self, mode, *arrays):
        arrays = [np.asarray(x) for x in arrays]
        if self.pool is None or arrays[0].ndim == 1:
            # Local scalar callbacks share scratch state.
            with self.lock:
                return super().batched(mode, *arrays)
        shape = arrays[0].shape[:-1]
        batch = [tuple(a[index] for a in arrays) for index in np.ndindex(shape)]
        values = [BallData(**value) for value in self.pool.map(mode, batch)]
        return jax.tree.map(lambda *v:np.stack(v).reshape((*shape,*v[0].shape)), *values)


class OrcaBallEnv(mjx_env.MjxEnv):
    def __init__(self, config, workers):
        super().__init__(config_dict.ConfigDict(dict(ctrl_dt=DT, sim_dt=config["physics"]["timestep"])))
        self.native = NativeBallPhysics(config, workers)

    @property
    def mj_model(self):
        return self.native.model

    @property
    def mjx_model(self):
        return None

    @property
    def xml_path(self):
        return "generated:S17"

    @property
    def action_size(self):
        return 17

    @staticmethod
    def obs(data):
        return dict(state=data.state, privileged_state=data.privileged)

    def reset(self, rng):
        key = jax.random.bits(rng, (1,), dtype=jp.uint32)
        data = self.native.call("reset", key)
        info = dict(key=key, tick=jp.zeros(1, dtype=jp.int32))
        return mjx_env.State(data, self.obs(data), data.reward, data.done, {}, info)

    def step(self, state, action):
        key, tick = state.info["key"], state.info["tick"]
        data = self.native.call("step", state.data.words, action, key, tick, state.data.center)
        return state.replace(data=data, obs=self.obs(data), reward=data.reward,
                             done=data.done, info=dict(state.info, tick=tick+1))


def make_teacher(sim, path, seeds, jitter, preload):
    observations, actions, trials = [], [], []
    for seed in seeds:
        obs, acts = [], []

        def teacher(env):
            target = env.reference((env.step_count+1)*DT)
            obs.append(env.observe())
            acts.append(env.normalize(target))
            return target

        episode, _ = replay(sim, seed, jitter=jitter, preload=preload, policy=teacher)
        trials.append(episode)
        if episode["success"]:
            observations.append(obs)
            actions.append(acts)
    save_json(path.with_suffix(".json"), trials)
    if len(observations) < 4:
        raise RuntimeError(f"Only {len(observations)} clean successful demonstrations")
    np.savez_compressed(path, obs=np.asarray(observations), action=np.asarray(actions))


def fit_bc(net, params, dataset, steps, seed, phase_only=False):
    with np.load(dataset) as bank:
        obs, act = bank["obs"], bank["action"]
    if phase_only:
        mask = np.arange(obs.shape[-1]) == PHASE_OBS_COLUMN
        obs = obs*mask
        layer = params[1]["params"]["hidden_0"]
        layer["kernel"] = layer["kernel"]*jp.asarray(mask)[:, None]
    # Split on complete simulation starts. Balance closure and holding frames.
    train_count = max(2, len(obs)*3//4)
    divide = 80
    views = (obs[:train_count,:divide], act[:train_count,:divide],
             obs[:train_count,divide:], act[:train_count,divide:],
             obs[train_count:], act[train_count:])
    arrays = tuple(jp.asarray(x.reshape(-1,x.shape[-1]), jp.float32) for x in views)
    return fit_matched_bc(net, params, arrays, steps, seed)


def policy_function(net, params, residual, residual_after=0.):
    inference = jax.jit(networks.make_inference_fn(net)(params, deterministic=True))
    rng = jax.random.PRNGKey(0)

    def run(sim):
        # The actor ignores the privileged state. Use the exact actor observation
        # and action transform from the native training worker.
        time = (sim.step_count+1)*DT
        if residual and time < residual_after:
            return sim.reference(time)
        action, _ = inference(dict(state=sim.observe(residual)), rng)
        action = np.clip(np.asarray(action), -1., 1.)
        if residual:
            return sim.reference(time)+RESIDUAL_BOUND*action
        return sim.low+(action+1.)*.5*(sim.high-sim.low)

    return run


def aggregate(episodes):
    return dict(success=float(np.mean([r["success"] for r in episodes])),
                lift=float(np.mean([r["lifted"] for r in episodes])),
                hold_sec=float(np.mean([r["terminal_hold_sec"] for r in episodes])),
                peak_strain=max(r["peak_strain"] for r in episodes),
                peak_force_n=max(r["peak_force_n"] for r in episodes),
                peak_depth_m=max(r["peak_penetration_m"] for r in episodes),
                post_release_bad_force_n=max(r["post_release_forbidden_force_n"] for r in episodes),
                numerical_failures=sum(not r["numerical_ok"] for r in episodes),
                return_mean=float(np.mean([r["return_sum"] for r in episodes])))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=OUT/"inputs/grasp_plan.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--method", choices=("reference","demo","pure","bc","residual"), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--start", type=int, default=1000)
    p.add_argument("--count", type=int, default=6)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--evals", type=int, default=3)
    p.add_argument("--issue-push", type=float, default=0.)
    p.add_argument("--train-push", type=float, default=0.)
    p.add_argument("--jitter", type=float, default=.002)
    p.add_argument("--preload", type=float, default=.5)
    p.add_argument("--residual-after", type=float, default=0.)
    p.add_argument("--young", type=float)
    p.add_argument("--damping", type=float, default=.002)
    p.add_argument("--friction", type=float, default=FRICTION)
    p.add_argument("--timestep", type=float, default=.002)
    p.add_argument("--course", type=float, default=1.)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--std", type=float)
    p.add_argument("--learning-rate", type=float, default=3e-5)
    p.add_argument("--bc-updates", type=int, default=3000)
    p.add_argument("--bc-phase-only", action="store_true")
    p.add_argument("--dataset", type=Path)
    p.add_argument("--checkpoint", type=Path)
    a = p.parse_args()
    if not 0. <= a.course <= 1.:
        p.error("--course must be between 0 and 1")
    if a.steps and a.method in ("reference", "demo"):
        p.error("This method does not run PPO")
    if a.method == "bc" and not (a.dataset or a.checkpoint):
        p.error("BC requires matched demonstrations")
    a.output.mkdir(parents=True, exist_ok=False)
    plan = load_plan(a.plan)
    physics = dict(timestep=a.timestep, young=a.young, friction=a.friction, damping=a.damping)
    sim = BallGrasp(plan, **physics)
    (a.output/"model.xml").write_text(sim.xml)
    setting = dict(plan=asdict(plan), physics=physics, residual=a.method=="residual",
                   residual_after=a.residual_after,
                   jitter=a.jitter, push=a.train_push, preload=a.preload, course=a.course)
    setting = json.loads(json.dumps(setting, default=lambda x:x.tolist()))
    save_json(a.output/"config.json", dict(arguments={k:str(v) if isinstance(v, Path) else v
              for k,v in vars(a).items()}, native=setting))
    seeds = range(a.start, a.start+a.count)
    if a.method == "demo":
        make_teacher(sim, a.output/"demonstrations.npz", seeds, a.jitter, a.preload)
        return
    started = time.monotonic()
    records = []
    env = net = params = None
    if a.method != "reference":
        jax.config.update("jax_pmap_shmap_merge", False)
        jax.config.update("jax_default_matmul_precision", "highest")
        env = OrcaBallEnv(setting, a.workers if a.steps else 0)
        std = a.std if a.std is not None else (.20 if a.method == "pure" else .10)
        net, params = initialize(env, a.seed, std)
        head = params[1]["params"]["hidden_2"]
        head["kernel"] = head["kernel"].at[:,:17].set(0.)
        mean = np.zeros(17) if a.method == "residual" else np.arctanh(np.clip(sim.normalize(plan.ctrl_open), -.995, .995))
        head["bias"] = head["bias"].at[:17].set(mean)
        if a.checkpoint:
            params = pickle.loads(a.checkpoint.read_bytes())
        elif a.method == "bc":
            params, losses = fit_bc(net, params, a.dataset, a.bc_updates, a.seed, a.bc_phase_only)
            save_json(a.output/"bc_loss.json", losses)

    def evaluate(step, _policy, current):
        number = int(step)
        directory = a.output/f"step_{number:09d}"
        directory.mkdir(exist_ok=False)
        policy = policy_function(net, current, setting["residual"], a.residual_after) if current is not None else None
        episodes = []
        for seed in seeds:
            ep, trajectory = replay(sim, seed, jitter=a.jitter, push=a.issue_push, preload=a.preload,
                                    precise=True, policy=policy, trace=seed==a.start)
            episodes.append(ep)
            if trajectory is not None:
                np.savez_compressed(directory/"trajectory.npz", **trajectory)
        save_json(directory/"episodes.json", episodes)
        if current is not None:
            (directory/"params.pkl").write_bytes(pickle.dumps(jax.device_get(current)))
        row = dict(step=number, elapsed_sec=time.monotonic()-started, **aggregate(episodes))
        records.append(row)
        with (a.output/"metrics.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(records)
        print("EVAL", json.dumps(row), flush=True)

    if a.steps:
        try:
            train.train(environment=env, num_timesteps=a.steps, num_envs=8, num_eval_envs=1,
                episode_length=EPISODE_STEPS, batch_size=8, num_minibatches=4, unroll_length=20,
                num_updates_per_batch=4, num_resets_per_eval=0, learning_rate=a.learning_rate,
                entropy_cost=.0001, discounting=.99, normalize_observations=False, reward_scaling=1.,
                network_factory=network_factory, wrap_env_fn=partial(wrapper.wrap_for_brax_training, full_reset=True),
                seed=a.seed, num_evals=a.evals, run_evals=False, restore_params=params, restore_value_fn=True,
                policy_params_fn=evaluate)
        finally:
            if env.native.pool is not None:
                env.native.pool.close()
    else:
        evaluate(0, None, params)
    stats = {}
    for key in ("success", "hold_sec", "return_mean"):
        best = max(records, key=lambda row:row[key])
        stats[key] = dict(first=records[0][key], last=records[-1][key], max=best[key], best_step=best["step"])
    save_json(a.output/"summary.json", dict(status="completed", metrics=stats, rows=records))
    print("DONE", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
