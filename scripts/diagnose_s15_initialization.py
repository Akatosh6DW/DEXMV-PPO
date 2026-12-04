"""Measure initial action coverage without claiming rollout success."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from s15_controllers import INITIALIZE, make_env, runner, zero_mean_copy
from s13_runtime import digest, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    env = make_env("S07", args.input/"model.xml", "pure", args.input/"reference.npz")
    state = env.reset(jax.random.PRNGKey(164000))
    with np.load(args.input/"reference.npz") as reference:
        keys = reference.files
    rows = []
    lower, upper = np.asarray(env._lowers), np.asarray(env._uppers)
    names = [env.mj_model.joint(int(j)).name for j in env.mj_model.actuator_trnid[:, 0]]
    for mean, std in (("reset", .1), ("reset", .7), ("midrange", .1)):
        net, params = INITIALIZE(env, 16001, std)
        if mean == "midrange":
            params = zero_mean_copy(params)
        policy = runner.networks.make_inference_fn(net)(params, deterministic=False)
        keys_jax = jax.random.split(jax.random.PRNGKey(164001), 4096)
        actions = np.asarray(jax.jit(jax.vmap(lambda key: policy(state.obs, key)[0]))(keys_jax))
        targets = lower+(actions+1)*.5*(upper-lower)
        per_joint = [dict(joint=name, normalized_mean=float(actions[:,i].mean()),
            target_mean_rad=float(targets[:,i].mean()), target_std_rad=float(targets[:,i].std()),
            p05_rad=float(np.quantile(targets[:,i], .05)), p95_rad=float(np.quantile(targets[:,i], .95)),
            near_action_limit_fraction=float(np.mean(np.abs(actions[:,i])>.98))) for i,name in enumerate(names)]
        rows.append(dict(mean_initialization=mean, raw_normal_std=std, joints=per_joint,
            median_target_std_rad=float(np.median(np.std(targets, axis=0))),
            near_action_limit_fraction=float(np.mean(np.abs(actions)>.98))))
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(scope="4096 action samples at one reset state, not trajectories or success rates",
        mean_variants="midrange uses only joint bounds, not reference angles", rows=rows,
        model_sha256=digest(args.input/"model.xml"), reference_read_only_for_metadata_keys=keys,
        source_sha256=digest(Path(__file__)))
    write_json(args.output/"diagnostic.json", result)
    print(json.dumps([{k:v for k,v in r.items() if k!="joints"} for r in rows]))


if __name__ == "__main__":
    main()
