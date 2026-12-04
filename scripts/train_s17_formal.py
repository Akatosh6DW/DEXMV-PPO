"""Train one fixed S17 stage and record native matched evaluations."""

import argparse
import csv
from dataclasses import asdict
from functools import partial
import json
import os
from pathlib import Path
import pickle
import time

import numpy as np

from probe_s17_ball import load_plan, save_json
from s17_ball import DT, FRICTION, OUT, RESIDUAL_BOUND
from s17_formal_control import DEV_SEEDS, INTERVAL, MATERIAL, METHODS, compose, gain
from s17_formal_replay import evaluate, load_layers, pool, predict

PLAN = OUT/"inputs"/"grasp_plan.json"


def train_job(args):
    from train_s17_ball import (EPISODE_STEPS, OrcaBallEnv, fit_bc, initialize, jax, jp, network_factory,
                                networks, train, wrapper)

    jax.config.update("jax_pmap_shmap_merge", False)
    jax.config.update("jax_default_matmul_precision", "highest")
    settings = MATERIAL[args.material]
    plan = load_plan(PLAN)
    physics = {key:settings[key] for key in ("timestep", "young", "damping")}
    physics["friction"] = FRICTION
    physics["aligned_single"] = True
    config = dict(plan=asdict(plan), physics=physics, residual=args.method=="residual",
                  jitter=.002, push=settings["push"] if args.parent is not None else 0.,
                  preload=settings["preload"], course=args.course, incremental=args.incremental)
    config = json.loads(json.dumps(config, default=lambda x:x.tolist()))
    env = OrcaBallEnv(config, args.workers)
    sim = env.native.worker.sim
    net, params = initialize(env, args.seed, .1)
    head = params[1]["params"]["hidden_2"]
    head["kernel"] = head["kernel"].at[:, :17].set(0.)
    mean = np.zeros(17) if args.method=="residual" or args.parent or args.incremental else np.arctanh(
        np.clip(sim.normalize(plan.ctrl_open), -.995, .995))
    head["bias"] = head["bias"].at[:17].set(mean)
    source = None
    if args.parent:
        source = pickle.loads(args.parent.read_bytes())
    if args.init:
        params = pickle.loads(args.init.read_bytes())
        if args.parent:
            raise ValueError("Use either a fresh branch or an initialized standalone policy")
    elif args.method == "bc" and args.parent is None:
        params, losses = fit_bc(net, params, args.dataset, 4000, args.seed)
        save_json(args.output/"bc_loss.json", losses)

    class Antidisturbance(wrapper.Wrapper):
        def __init__(self, env):
            super().__init__(env)
            self.parent = networks.make_inference_fn(net)(source, deterministic=True)
            self.rng = jax.random.PRNGKey(0)
            self.scale = RESIDUAL_BOUND if args.method == "residual" else jp.asarray((sim.high-sim.low)/2)

        def reset(self, key):
            state = self.env.reset(key)
            return state.replace(info=dict(state.info, latch=jp.float32(0)))

        def step(self, state, action):
            base = self.parent(state.obs, self.rng)[0].clip(-1., 1.)
            latch = gain(state.info["latch"], state.obs["state"], state.info["tick"][0], jp)
            combined, _, _ = compose(base, action, latch, self.scale, jp)
            nxt = self.env.step(state, combined)
            return nxt.replace(info=dict(nxt.info, latch=latch))

    active_env = Antidisturbance(env) if args.parent else env
    (args.output/"model.xml").write_text(sim.xml)
    save_json(args.output/"config.json", {k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()})
    parent = load_layers(args.parent)
    records = []
    start_time = time.monotonic()
    actor = networks.make_inference_fn(net)
    save_every = args.interval

    def callback(step, _unused, weights):
        numeric_step = int(step)
        stage = args.output/f"step_{numeric_step:09d}"
        stage.mkdir(exist_ok=False)
        path = stage/"params.pkl"
        partial_path = path.with_suffix(".new")
        with partial_path.open("wb") as stream:
            pickle.dump(jax.device_get(weights), stream)
        os.replace(partial_path, path)
        layers = load_layers(path)
        if numeric_step == 0:
            samples = np.random.default_rng(117).uniform(-1, 1, (8, len(sim.observe()))).astype(np.float32)
            expected, _ = actor(weights, deterministic=True)(dict(state=jp.asarray(samples)), jax.random.PRNGKey(0))
            error = float(np.max(np.abs(predict(layers, samples)-np.asarray(expected))))
            if error>2e-6:
                raise ValueError(f"NumPy actor differs from Brax by {error}")
            save_json(args.output/"actor_parity.json", dict(max_abs_error=error))
        result = dict(step=numeric_step)
        for condition in ("nominal", "single"):
            metrics = evaluate(executor, plan=PLAN, material=args.material, condition=condition,
                method=args.method, layers=layers, seeds=DEV_SEEDS[:args.dev_count],
                directory=stage/condition, parent=parent, incremental=args.incremental, traces=condition=="nominal")
            result.update({f"{condition}_{k}":v for k,v in metrics.items()})
        if args.incremental and args.course < 1.:
            metrics = evaluate(executor, plan=PLAN, material=args.material, condition="nominal",
                method=args.method, layers=layers, seeds=DEV_SEEDS[:args.dev_count], directory=stage/"course_domain",
                parent=parent, incremental=True, course=args.course, traces=False)
            result.update({f"course_{k}":v for k,v in metrics.items()})
        result["elapsed_sec"] = time.monotonic()-start_time
        records.append(result)
        with (args.output/"metrics.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result))
            writer.writeheader()
            writer.writerows(records)
        print("EVAL", json.dumps(result), flush=True)

    executor = pool(args.eval_workers)
    try:
        train.train(environment=active_env, num_timesteps=args.steps, num_envs=args.num_envs, num_eval_envs=1,
            episode_length=EPISODE_STEPS, batch_size=args.num_envs, num_minibatches=4, unroll_length=20,
            num_updates_per_batch=4, num_resets_per_eval=0, learning_rate=3e-5,
            entropy_cost=.0001, discounting=.99, normalize_observations=False, reward_scaling=1.,
            network_factory=network_factory, wrap_env_fn=partial(wrapper.wrap_for_brax_training, full_reset=True),
            seed=args.seed, num_evals=1+args.steps//save_every, run_evals=False, restore_params=params,
            restore_value_fn=True, policy_params_fn=callback)
    finally:
        executor.close()
        if env.native.pool is not None:
            env.native.pool.close()
    if [row["step"] for row in records] != list(range(0, args.steps+1, save_every)):
        raise ValueError("Unexpected Brax checkpoint series")
    result = {}
    for field in [k for k in records[0] if k.endswith(("_delivery", "_sustained", "_strict_hold"))]:
        best = max(records, key=lambda row:row[field])
        result[field] = dict(first=records[0][field], last=records[-1][field], max=best[field], best_step=best["step"])
    save_json(args.output/"summary.json", dict(status="completed", budgets=dict(steps=args.steps), metrics=result,
                                              rows=records))
    print("DONE", json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--material", choices=MATERIAL, required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--incremental", action="store_true")
    parser.add_argument("--course", type=float, default=1.)
    parser.add_argument("--interval", type=int, default=INTERVAL)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--eval-workers", type=int, default=4)
    parser.add_argument("--dev-count", type=int, default=len(DEV_SEEDS))
    parser.add_argument("--num-envs", type=int, default=32)
    args = parser.parse_args()
    if args.steps <= 0 or args.interval <= 0 or args.steps%args.interval or args.interval%(args.num_envs*80):
        parser.error("Steps and interval must be exact multiples of the PPO update block")
    if args.method == "bc" and not (args.dataset or args.init or args.parent):
        parser.error("BC needs matched demonstrations")
    args.output.mkdir(parents=True, exist_ok=False)
    train_job(args)


if __name__ == "__main__":
    main()
