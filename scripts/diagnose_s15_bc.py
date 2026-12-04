"""Quantify imitation error in joint radians on the unchanged demonstration set.

These are offline policy outputs, not executed joint errors or recovery labels.
"""

import argparse
import json
from pathlib import Path
import pickle

import jax
import jax.numpy as jp
import numpy as np
from s15_controllers import INITIALIZE, make_env
from s13_runtime import digest, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    config = json.loads((args.run/"run_config.json").read_text())
    if config["method"] != "guided":
        raise ValueError("This diagnostic is for the matched BC/PPO family")
    dataset = Path(config["dataset"])
    if digest(dataset) != config["dataset_sha256"]:
        raise ValueError("Dataset changed")
    env = make_env("S07", config["model"], "pure", config["reference"])
    net, _ = INITIALIZE(env, 16001, .1)
    with np.load(dataset) as packet:
        obs, actions, active = packet["obs"], packet["action"], packet["active"].astype(bool)
    times = np.broadcast_to(np.arange(obs.shape[1]), active.shape)
    scale = np.asarray(env._uppers-env._lowers)/2
    phases = dict(acquisition=(times < 30), before_release=(times >= 30)&(times < 60),
        holding=(times >= 60))
    split = max(2, len(obs)*3//4)
    validation = np.broadcast_to((np.arange(len(obs)) >= split)[:, None], active.shape)
    all_rows = []
    for path in args.checkpoints:
        params = pickle.loads(path.read_bytes())
        def predict(o):
            return jp.tanh(net.policy_network.apply(params[0], params[1], {"state":o})[..., :17])
        predicted = np.asarray(jax.jit(predict)(jp.asarray(obs.reshape(-1, 123)))).reshape(actions.shape)
        error = (predicted-actions)*scale
        for partition, selected in (("train", ~validation), ("validation", validation)):
            for phase, mask in phases.items():
                values = error[active & selected & mask]
                all_rows.append(dict(checkpoint=str(path), sha256=digest(path), partition=partition,
                    phase=phase, sample_count=len(values), rms_target_error_rad=float(np.sqrt(np.mean(values**2))),
                    max_target_error_rad=float(np.abs(values).max()),
                    p95_abs_target_error_rad=float(np.quantile(np.abs(values), .95)),
                    per_joint_rms_rad=np.sqrt(np.mean(values**2, axis=0)).tolist()))
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(scope="offline demonstration action regression, not executed trajectories or success",
        rows=all_rows, dataset_sha256=digest(dataset), config_sha256=digest(args.run/"run_config.json"),
        source_sha256=digest(Path(__file__)), validation_episodes=len(obs)-split)
    write_json(args.output/"diagnostic.json", result)
    print(json.dumps([{k:v for k,v in r.items() if k not in ("per_joint_rms_rad", "sha256")} for r in all_rows]))


if __name__ == "__main__":
    main()
