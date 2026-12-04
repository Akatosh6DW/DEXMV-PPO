"""Reuse the qualified S16 batch evaluator on the next frozen open-start checkpoint."""

from argparse import ArgumentParser
from pathlib import Path
import pickle

import jax
import numpy as np

import s16_compact_probe as compact
from replay_s19_s16_holdout import checked_prefix, checkpoint_network


CONDITION = 'push960'
QUALIFICATION_STEP = 10240
TARGET_STEP = 20480


def binding(run, checkpoint, seeds):
    return dict(checkpoint_sha256=compact.digest(checkpoint),
                run_config_sha256=compact.digest(run/'run_config.json'), condition=CONDITION,
                seeds=seeds, backend='cpu', batch=compact.BATCH,
                source_sha256=compact.digest(compact.ROOT/'scripts/evaluate_s19_s16_curriculum.py'),
                standard_open_reset=True)


def main(base):
    for path, fingerprint in compact.read(compact.HISTORY/'provenance.json')['source_sha256'].items():
        if compact.digest(compact.ROOT/path) != fingerprint:
            raise ValueError(f'Frozen S16 source changed: {path}')
    seeds = compact.read(compact.STUDY/'S15/F01_registered/protocol.json')['heldout_seeds']
    anchor = compact.read(base/f'{CONDITION}_initial_qpos.json')
    run, cfg, model, reference = compact.native_run('residual', 1, compact.rows_for(compact.SERIES['open']), seeds)
    case_root = base/'residual/open/p1'/CONDITION
    source_folder = case_root/f'step_{QUALIFICATION_STEP:09d}'
    source_checkpoint = run/f'step_{QUALIFICATION_STEP:09d}/params.pkl'
    evidence = source_folder/'compact_batch_proof.json'
    prior = compact.read(evidence)
    archive = compact.read(source_folder/'episodes.json')
    prior_binding = binding(run, source_checkpoint, seeds)
    if (prior['binding'] != prior_binding or prior['fields'] != list(compact.FIELDS)
            or prior['verified_seeds'] != seeds[:compact.BATCH]
            or prior['source_sha256'] != compact.digest(Path(compact.__file__))
            or prior['prefix_sha256'] != compact.digest(source_folder/'replay_progress.json')
            or archive['binding'] != prior_binding or archive['initial_qpos'] != anchor
            or [case['seed'] for case in archive['episodes']] != seeds):
        raise ValueError('S16 source panel does not qualify this evaluator for the same environment')

    checkpoint = run/f'step_{TARGET_STEP:09d}/params.pkl'
    target = case_root/f'step_{TARGET_STEP:09d}'
    target.mkdir(parents=True, exist_ok=True)
    current = binding(run, checkpoint, seeds)
    result = target/'episodes.json'
    if result.is_file():
        saved = compact.read(result)
        if (saved['binding'] != current or saved['initial_qpos'] != anchor
                or [case['seed'] for case in saved['episodes']] != seeds):
            raise ValueError('Existing S16 result does not match the registered panel')
        return

    source = dict(binding=current, qualification_sha256=compact.digest(evidence),
                  source_panel_sha256=compact.digest(source_folder/'episodes.json'),
                  evaluator_sha256=compact.digest(Path(__file__)))
    progress = target/'replay_progress.json'
    record_path = target/'compact_runtime.json'
    if record_path.is_file():
        if compact.read(record_path) != source:
            raise ValueError('Existing S16 suffix used a different evaluator')
    elif progress.is_file():
        raise ValueError('S16 already has an independent suffix in progress')
    else:
        compact.save(record_path, source, freeze=True)
    episodes, initial = checked_prefix(progress, current)
    if initial != anchor[:len(episodes)]:
        raise ValueError('Existing S16 suffix has different initial states')

    if len(episodes) < len(seeds):
        env = compact.make_env('S07', model, 'residual', reference, condition=CONDITION,
                               pad_shaping=cfg['pad_shaping'], height_weight=cfg['height_weight'])
        compact.release_initialization_memory()
        network, _ = checkpoint_network(env, 0, .1)
        evaluator = compact.compact_evaluator(env, network)
        params = pickle.loads(checkpoint.read_bytes())
        if not all(np.isfinite(value).all() for value in jax.tree_util.tree_leaves(params)):
            raise ValueError('Nonfinite S16 checkpoint')
        for start in range(len(episodes), len(seeds), compact.BATCH):
            stop = start+compact.BATCH
            batch, resets = compact.evaluate_block(evaluator, params, seeds[start:stop])
            if resets != anchor[start:stop] or [case['seed'] for case in batch] != seeds[start:stop]:
                raise ValueError('S16 batch used different initial states')
            episodes.extend(batch)
            initial.extend(resets)
            compact.save(progress, dict(binding=current, initial_qpos=initial, episodes=episodes))
            print(f'S16 {TARGET_STEP} committed {len(episodes)}/{len(seeds)}', flush=True)
    compact.save(result, dict(binding=current, initial_qpos=initial, episodes=episodes), freeze=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    main(parser.parse_args().base)
