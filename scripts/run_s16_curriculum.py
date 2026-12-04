"""Compare a geometry reset curriculum with open-start PPO under one controller."""

import argparse
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jp
import numpy as np

import run_s15_job as job
from mujoco_playground._src import wrapper
from run_s14_workspace import WorkspaceTraining
from s13_runtime import digest, write_csv, write_json
from s15_controllers import INITIALIZE, load_parent, zero_mean_copy


INCREMENT_RAD = .06
RESET_RANGES = {"open": (0., 0.), "near": (.95, 1.), "approach": (.45, .85)}


def initialize_incremental(env, seed, std):
    net, params = INITIALIZE(env, seed, std)
    return net, zero_mean_copy(params)


class IncrementalControl(wrapper.Wrapper):
    def step(self, state, action):
        target = state.data.ctrl + INCREMENT_RAD * jp.clip(action, -1., 1.)
        return self.env.step(state, self.env.ctrl_to_action(target))


class PregraspReset(wrapper.Wrapper):
    def __init__(self, env, angles, targets, fractions):
        super().__init__(env)
        self.angles = jp.asarray(angles)
        self.targets = jp.asarray(targets)
        self.fractions = fractions

    def reset(self, rng):
        state = self.env.reset(rng)
        low, high = self.fractions
        fraction = jax.random.uniform(jax.random.fold_in(rng, 170100), (), minval=low, maxval=high)
        initial = jp.asarray(self.env._config.initial_ctrl)
        targets = initial + fraction * (self.targets - initial)
        qids = self.env._hand_qids
        qpos = state.data.qpos.at[qids].set(jp.clip(state.data.qpos[qids]
            + fraction * (self.angles - initial), self.env._lowers, self.env._uppers))
        data = self.env._forward_physics(state.data.replace(qpos=qpos, ctrl=targets))
        last_act = (state.info["last_act"] if self.env.arm == "residual"
                    else self.env.ctrl_to_action(targets))
        info = dict(state.info, last_act=last_act, desired_ctrl=targets,
                    finger_normal_force=self.env._forces(data))
        return state.replace(data=data, info=info, obs=self.env._obs(data, info))


def geometric_pose(inp, probe):
    config = json.loads((probe/"config.json").read_text())
    report = json.loads((probe/"summary.json").read_text())
    if (report["status"] != "completed" or config["motion_reference_used"] is not False
            or config["model_sha256"] != digest(inp/"model.xml")
            or config["task_packet_sha256"] != digest(inp/"reference.npz")):
        raise ValueError("Require a completed geometry-only fit to this task model")
    for fit, fitted in enumerate(report["fits"]):
        for preload in config["flexion_preloads_rad"]:
            rows = [r for r in report["rows"] if r["fit"] == fit and r["preload_rad"] == preload]
            if len(rows) == len(config["jitter_offsets_m"]) and all(
                r["final_strict_hold_sec"] >= 1.9 and not r["initial_forbidden"]
                and not r["forbidden_after_release"] and r["max_depth_m"] <= .003 for r in rows
            ):
                angles = np.asarray(fitted["ctrl"], dtype=np.float32)
                targets = angles.copy()
                targets[[8, 9, 11, 12, 15, 16]] += preload
                return angles, targets, dict(fit=fit, preload_rad=preload,
                    geometry_configs_sha256=digest(probe/"config.json"),
                    geometry_summary_sha256=digest(probe/"summary.json"))
    raise ValueError("No geometry fit held under the three preregistered offsets")


def short_diagnostic(env, net, seeds):
    inference = job.runner.networks.make_inference_fn(net)
    keys = jax.vmap(jax.random.PRNGKey)(jp.asarray(seeds))

    def evaluate(params):
        policy = inference(params, deterministic=True)

        def episode(key):
            state = env.reset(key)

            def step(current, _):
                nxt = jax.lax.cond(current.done == 0,
                    lambda s: env.step(s, policy(s.obs, key)[0]), lambda s: s, current)
                return nxt, nxt.metrics["pad_hold_sec"]

            last, holds = jax.lax.scan(step, state, None, length=110)
            return jp.max(holds), last.metrics["pad_hold_sec"], last.done

        return jax.vmap(episode)(keys)

    return jax.jit(evaluate)


def main(*, allow_residual=False, geometry_input=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--reset-stage", choices=RESET_RANGES, required=True)
    parser.add_argument("--geometry-probe", type=Path)
    parser.add_argument("--curriculum-parent", type=Path)
    parser.add_argument("--approach-reset-range", type=float, nargs=2, metavar=("LOW", "HIGH"))
    args, rest = parser.parse_known_args()

    def value(flag):
        return rest[rest.index(flag) + 1]

    method = value("--method")
    methods = ("ppo", "residual") if allow_residual else ("ppo",)
    if value("--stage") != "base" or method not in methods:
        parser.error("Use a supported curriculum base command")
    incremental = method == "ppo"
    increment = INCREMENT_RAD if incremental else None
    if (args.reset_stage != "open") != bool(args.geometry_probe):
        parser.error("Provide a physically tested geometry probe for a pregrasp stage")
    output, inp = Path(value("--output")), Path(value("--input"))
    if not output.name.startswith("S16_"):
        parser.error("Use independent S16 development paths under the S15 runner root")
    seed = int(value("--seed"))
    parent, prior_steps = None, 0
    if args.curriculum_parent:
        parent, config = load_parent(args.curriculum_parent, inp, method)
        summary = json.loads((args.curriculum_parent.parent.parent/"summary.json").read_text())
        if (config["seed"] != seed or config["geometry_curriculum"]["increment_rad"] != increment
                or summary["status"] != "completed"
                or args.curriculum_parent.parent.name != f"step_{summary['final_step']:09d}"):
            raise ValueError("Use the completed same-seed stage endpoint")
        prior_steps = config["geometry_curriculum"]["cumulative_online_budget"]
    fractions = RESET_RANGES[args.reset_stage]
    if args.approach_reset_range is not None:
        low, high = args.approach_reset_range
        if args.reset_stage != "approach" or not 0 < low < high <= 1.:
            parser.error("Use a strictly ordered reset range in (0, 1] for approach only")
        fractions = (low, high)
    pose = geometric_pose(geometry_input or inp, args.geometry_probe) if args.geometry_probe else None
    factory, original_train = job.make_env, job.runner.train.train
    original_initializer = job.runner.initialize_matched

    def make_env(*values, **kwargs):
        env = factory(*values, **kwargs)
        return IncrementalControl(env) if incremental else env

    def train(*values, **kwargs):
        training = kwargs["environment"]
        if pose is not None:
            angles, targets, _ = pose
            cylinder = training.env
            targets = np.clip(targets, *cylinder.mj_model.actuator_ctrlrange.T)
            training = WorkspaceTraining(PregraspReset(cylinder, angles, targets, fractions), training.radius)
        gate = job.runner.initial_gate(training, 16)
        kwargs["environment"] = training
        if parent is not None:
            kwargs["restore_params"] = parent
        metadata = dict(reset_stage=args.reset_stage, reset_fractions=fractions, increment_rad=increment,
            geometry=pose[2] if pose else None, video_trajectory_or_demonstration_actions_used=not incremental,
            shared_task_spawn_metadata_derived_from_reference_packet=True, evaluation_resets="open",
            diagnostic_seeds=list(range(170110, 170114)), optimizer_reset=True,
            training_initial_gate=gate,
            initialization="zero mean actuator increments" if incremental else "zero mean video residuals",
            parent_sha256=digest(args.curriculum_parent) if parent is not None else None,
            cumulative_online_budget=prior_steps + int(value("--steps")),
            source_sha256=digest(Path(__file__)))
        if not incremental:
            metadata["reference_phase_at_reset"] = "first frame"
            metadata["residual_bound_rad"] = training.residual_bound
        for name in ("run_config.json", "s15_config.json"):
            path = output/name
            config = json.loads(path.read_text())
            config["geometry_curriculum"] = metadata
            write_json(path, config)
        net, _ = INITIALIZE(training, seed, float(value("--std")))
        diagnose = short_diagnostic(training, net, metadata["diagnostic_seeds"])
        original_callback = kwargs["policy_params_fn"]
        rows = []

        def callback(step, policy, params):
            original_callback(step, policy, params)
            best, last, done = jax.device_get(diagnose(params))
            rows.append(dict(step=int(step), cumulative_steps=prior_steps + int(step),
                strict_one_second=float(np.mean(last >= 1.)), max_hold_sec=float(np.max(best)),
                mean_last_hold_sec=float(np.mean(last)), termination_rate=float(np.mean(done))))
            write_csv(output/"stage_diagnostic.csv", rows)
            print("CURRICULUM", json.dumps(rows[-1]), flush=True)

        kwargs["policy_params_fn"] = callback
        return original_train(*values, **kwargs)

    job.make_env, job.runner.train.train = make_env, train
    if incremental:
        job.runner.initialize_matched = initialize_incremental
    sys.argv = [sys.argv[0], *rest]
    try:
        job.main()
    finally:
        job.make_env, job.runner.train.train = factory, original_train
        job.runner.initialize_matched = original_initializer


if __name__ == "__main__":
    main()
