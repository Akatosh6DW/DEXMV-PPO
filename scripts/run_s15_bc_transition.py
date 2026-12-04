"""Change only BC sampling of the 1.5--3s transition, retaining PPO recipe."""

import json
from pathlib import Path
import sys

import jax.numpy as jp
import numpy as np
import run_s15_job as job
from s13_runtime import digest, write_json


def transition_arrays(obs, action, active):
    split = max(2, len(obs)*3//4)
    train = np.arange(len(obs))[:, None] < split
    time = np.arange(obs.shape[1])[None, :]
    masks = [active & train & (time < 30),
             active & train & (time >= 30) & (time < 60),
             active & train & (time >= 60), active & ~train]
    if not all(mask.any() for mask in masks):
        raise ValueError("Missing BC phase or validation samples")
    early, transition, hold, valid = masks
    repeat = max(1, round(hold.sum()/transition.sum()))
    late_obs = np.concatenate([np.tile(obs[transition], (repeat, 1)), obs[hold]])
    late_action = np.concatenate([np.tile(action[transition], (repeat, 1)), action[hold]])
    arrays = (obs[early], action[early], late_obs, late_action, obs[valid], action[valid])
    meta = dict(train_episodes=split, validation_episodes=len(obs)-split,
        phase_unique_counts=[int(m.sum()) for m in masks], transition_repetitions=repeat,
        batch_phase_probabilities=[.5, .5*repeat*transition.sum()/len(late_obs),
                                  .5*hold.sum()/len(late_obs)],
        original_sampling="128 frames before 1.5s + 128 frames from all later times",
        change="same early half; late half approximately balanced between 1.5--3s and holding",
        unique_demonstrations_changed=False, virtual_repeat_only=True)
    return tuple(jp.asarray(x) for x in arrays), meta


def main(entry=None):
    def value(flag):
        return sys.argv[sys.argv.index(flag)+1]
    if value("--stage") != "base" or value("--method") != "guided":
        raise ValueError("Requires fresh guided base training")
    output = Path(value("--output"))
    original_dataset, original_train = job.runner.dataset_arrays, job.runner.train.train
    sampling = {}

    def dataset(path, *args, **kwargs):
        original_dataset(path, *args, **kwargs)  # Original hashes, dimensions, split and leakage checks.
        with np.load(path, allow_pickle=False) as z:
            arrays, meta = transition_arrays(z["obs"], z["action"], z["active"].astype(bool))
        sampling.update(meta, dataset_sha256=digest(path), source_sha256=digest(Path(__file__)))
        write_json(output/"bc_sampling_config.json", sampling)
        return arrays

    def train(*values, **kwargs):
        for name in ("run_config.json", "s15_config.json"):
            path = output/name
            config = json.loads(path.read_text())
            config["bc_sampling_variant"] = sampling
            write_json(path, config)
        return original_train(*values, **kwargs)

    job.runner.dataset_arrays, job.runner.train.train = dataset, train
    try:
        (job.main if entry is None else entry)()
    finally:
        job.runner.dataset_arrays, job.runner.train.train = original_dataset, original_train


if __name__ == "__main__":
    main()
