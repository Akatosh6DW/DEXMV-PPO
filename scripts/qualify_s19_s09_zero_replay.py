"""Reuse physically identical S09 seed-9102 residual zero-step policies."""

import json
import pickle

import jax
import numpy as np

from report_s19_pose import ROOT, digest, read_checkpoint
from run_s19_guidance_history import save
from run_s19_pose_matrix import run_directory


FORMAL = ROOT/'S19/S09/formal'
HELDOUT = FORMAL/'heldout'
REGISTERED = ROOT/'S09/protocol.json'
TARGET_SEED = 9102
ARMS = ('recovery_R1', 'original')


def read(path):
    return json.loads(path.read_bytes())


def check_policy(run):
    checkpoint = run/'step_000000000/params.pkl'
    params = pickle.loads(checkpoint.read_bytes())
    head = params[1]['params']['hidden_2']
    kernel, bias = np.asarray(head['kernel']), np.asarray(head['bias'])
    if (kernel.shape[-1] != 34 or bias.shape != (34,) or np.any(kernel[:, :17]) or np.any(bias[:17])
            or any(not np.isfinite(value).all() for value in jax.tree_util.tree_leaves(params))):
        raise ValueError(f'S09 weights do not implement a constant zero action: {checkpoint}')
    return checkpoint


def main():
    protocol = read(REGISTERED)
    first = protocol['train_seeds'][0]
    source_hash = digest(REGISTERED)
    scenes = {stratum: list(range(start, start+count))
              for stratum, (start, count) in protocol['test_strata'].items()}
    plans, arms = {}, {}
    for arm in ARMS:
        source, target = [run_directory('S09', FORMAL, seed, arm, first) for seed in (first, TARGET_SEED)]
        checkpoints = [check_policy(run) for run in (source, target)]
        configs = [read(run/'run_config.json') for run in (source, target)]
        keys = configs[0].keys() | configs[1].keys()
        if (any(cfg['method'] != 'residual' or cfg['backend'] != 'cpu' for cfg in configs)
                or any(configs[0].get(key) != configs[1].get(key)
                       for key in keys - {'seed', 'output', 'sources'})):
            raise ValueError(f'S09 zero-step replays use different environments: {arm}')
        uniform = [HELDOUT/run.name/'uniform/step_000000000.json' for run in (source, target)]
        for run in (source, target):
            read_checkpoint(HELDOUT, run.name, 0, 'S09', 'uniform', scenes['uniform'], source_hash)
        old, new = (read(path) for path in uniform)
        if (any('zero_replay_source' in row for row in (old, new))
                or old['episodes'] != new['episodes'] or old['initial_qpos_sha256'] != new['initial_qpos_sha256']
                or any(row['residual_rms_rad'] for row in old['episodes'])):
            raise ValueError(f'S09 physical zero-step qualification failed: {arm}')
        source_panels = {}
        for stratum, seeds in scenes.items():
            if stratum == 'uniform':
                continue
            path = HELDOUT/source.name/stratum/'step_000000000.json'
            read_checkpoint(HELDOUT, source.name, 0, 'S09', stratum, seeds, source_hash)
            payload = read(path)
            if ('zero_replay_source' in payload or any(row['residual_rms_rad'] for row in payload['episodes'])
                    or any(payload['protocol'][key] != new['protocol'][key]
                           for key in ('mapped_reference_sha256', 'batch', 'evaluation_backend', 'training_backend'))):
                raise ValueError(f'Unexpected source for S09 zero-step replay: {path}')
            source_panels[stratum] = digest(path)
            plans[target.name, stratum] = payload
        arms[target.name] = dict(source_arm=source.name, source_panels=source_panels,
                                 source_checkpoint_sha256=digest(checkpoints[0]),
                                 target_checkpoint_sha256=digest(checkpoints[1]),
                                 target_checkpoint=str(checkpoints[1].resolve()),
                                 source_uniform_sha256=digest(uniform[0]), target_uniform_sha256=digest(uniform[1]),
                                 uniform_cases=len(scenes['uniform']))
    receipt = FORMAL/'zero_replay_qualification_s9102.json'
    save(receipt, dict(registered_protocol_sha256=source_hash, arms=arms), freeze=True)
    for (name, stratum), payload in plans.items():
        proof = arms[name]
        path = HELDOUT/name/stratum/'step_000000000.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            payload['protocol'].update(checkpoint=proof['target_checkpoint'],
                                       checkpoint_sha256=proof['target_checkpoint_sha256'])
            payload['zero_replay_source'] = dict(run=proof['source_arm'], sha256=proof['source_panels'][stratum],
                                                 qualification_sha256=digest(receipt))
            save(path, payload, freeze=True)
        read_checkpoint(HELDOUT, name, 0, 'S09', stratum, scenes[stratum], source_hash)
    print('Verified zero-step panels:', len(plans), flush=True)


if __name__ == '__main__':
    main()
