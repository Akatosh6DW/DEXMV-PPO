"""Qualify bounded S16 residual replays against a physical panel in the same scene."""

from argparse import ArgumentParser
from hashlib import sha256
from json import dumps
from os import getenv
from pathlib import Path
import pickle
from platform import machine, python_version

import jax
import jaxlib
import mujoco
import numpy as np

from evaluate_s19_s16_curriculum import METRICS, STEPS
from replay_s19_s16_holdout import checked_prefix, checkpoint_network
import s16_compact_probe as compact


def scene_binding(config):
    return {key: config[key] for key in (
        'model_sha256', 'reference_sha256', 'pad_shaping', 'height_weight',
        'actor_dim', 'critic_dim', 'method'
    )} | {'assets': config['s15']['model_assets_sha256'],
          'evaluation_resets': config['geometry_curriculum']['evaluation_resets']}


def binding(run, checkpoint, seeds, condition):
    return dict(checkpoint_sha256=compact.digest(checkpoint),
                run_config_sha256=compact.digest(run/'run_config.json'), condition=condition,
                seeds=seeds, backend='cpu', batch=compact.BATCH,
                source_sha256=compact.digest(compact.ROOT/'scripts/evaluate_s19_s16_curriculum.py'),
                standard_open_reset=True)


def panel_paths(root, run, step):
    name = f'step_{step:09d}'
    return root/name, run/name/'params.pkl'


def read_params(checkpoint, expected):
    payload = checkpoint.read_bytes()
    if sha256(payload).hexdigest() != expected['checkpoint_sha256']:
        raise ValueError(f'S16 checkpoint changed while loading: {checkpoint}')
    params = pickle.loads(payload)
    if not all(np.isfinite(value).all() for value in jax.tree_util.tree_leaves(params)):
        raise ValueError(f'Nonfinite S16 checkpoint: {checkpoint}')
    return params


def replay(evaluator, params, seeds, condition):
    initial, trace = jax.device_get(evaluator(params, np.asarray(seeds, dtype=np.int32)))
    if not np.isfinite(initial).all() or not all(np.isfinite(value).all() for value in trace.values()):
        raise ValueError(f'Nonfinite S16 scoring inputs at batch {seeds[0]}')
    _, episodes = compact.runner.summarize(trace, seeds)
    if condition == 'push960':
        compact.event_metrics(trace, episodes, condition)
    return episodes, initial.tolist()


def runtime_binding():
    cpu = Path('/proc/cpuinfo').read_text()
    flags = next((row.partition(':')[2].strip() for row in cpu.splitlines()
                  if row.startswith(('flags', 'Features'))), '')
    return dict(machine=machine(), cpu_features=flags, python=python_version(), jax=jax.__version__,
                jaxlib=jaxlib.__version__, mujoco=mujoco.__version__, numpy=np.__version__,
                backend=jax.default_backend(), matmul_precision=jax.config.jax_default_matmul_precision,
                x64=jax.config.jax_enable_x64, pmap_shmap_merge=jax.config.jax_pmap_shmap_merge,
                xla_flags=getenv('XLA_FLAGS'), devices=jax.local_device_count())


def shared_qualification(base, proof):
    signature = sha256(dumps(proof, sort_keys=True).encode()).hexdigest()
    path = base/'reproduction'/'compact_qualifications'/f'{signature}.json'
    if path.is_file() and compact.read(path) != proof:
        raise ValueError(f'Invalid S16 shared qualification: {path}')
    return path


def main(args):
    if jax.default_backend() != 'cpu' or jax.config.jax_default_matmul_precision != 'highest' or jax.config.jax_pmap_shmap_merge:
        raise ValueError('Use the registered S16 CPU interpreter and precision')
    for path, fingerprint in compact.read(compact.HISTORY/'provenance.json')['source_sha256'].items():
        if compact.digest(compact.ROOT/path) != fingerprint:
            raise ValueError(f'Frozen S16 source changed: {path}')
    seeds = compact.read(compact.STUDY/'S15/F01_registered/protocol.json')['heldout_seeds']
    if not seeds or len(seeds) % compact.BATCH:
        raise ValueError('Expected full registered S16 replay batches')
    anchor = compact.read(args.base/f'{args.condition}_initial_qpos.json')
    plan = compact.rows_for(compact.SERIES[args.series])
    if not 1 <= args.phase <= len(plan):
        raise ValueError('Requested phase is absent from the frozen series')
    run, cfg, model, reference = compact.native_run(args.arm, args.phase, plan, seeds)
    root = args.base/args.arm/args.series/f'p{args.phase}'/args.condition
    source_plan = compact.rows_for(compact.SERIES[args.qualification_series])
    if not 1 <= args.qualification_phase <= len(source_plan):
        raise ValueError('Qualification phase is absent from the frozen series')
    source_run, source_cfg, _, _ = compact.native_run(
        args.arm, args.qualification_phase, source_plan, seeds)
    scene = scene_binding(cfg)
    if scene != scene_binding(source_cfg):
        raise ValueError('Target and qualification policy use different evaluation scenes')
    source_root = args.base/args.arm/args.qualification_series/f'p{args.qualification_phase}'/args.condition
    source_dir, source_weight = panel_paths(source_root, source_run, args.qualification_step)
    archive_file = source_dir/'episodes.json'
    archive = compact.read(archive_file)
    metric = METRICS[args.condition]

    def valid_panel(record, policy_run, weight):
        return (record['binding'] == binding(policy_run, weight, seeds, args.condition)
                and record['initial_qpos'] == anchor
                and [row['seed'] for row in record['episodes']] == seeds
                and all(type(row[metric]) is bool for row in record['episodes']))

    if not valid_panel(archive, source_run, source_weight):
        raise ValueError('S16 qualification requires a committed physical panel in the same scene')
    target, weight = panel_paths(root, run, args.step)
    current = binding(run, weight, seeds, args.condition)
    result = target/'episodes.json'
    if result.is_file():
        if not valid_panel(compact.read(result), run, weight):
            raise ValueError('Completed S16 panel disagrees with the frozen inputs')
        return
    if args.audit_only:
        print(f'S16 {args.condition} {args.step}: target {current["checkpoint_sha256"]}, '
              f'archived control and {len(seeds)} initial states verified', flush=True)
        return

    target.mkdir(parents=True, exist_ok=True)
    progress = target/'replay_progress.json'
    certificate = target/'compact_scene_proof.json'
    holdout = seeds[:compact.BATCH]
    basis = dict(scene=scene, qualification_binding=archive['binding'],
                 archive_sha256=compact.digest(archive_file),
                 evaluator_sha256=compact.digest(Path(compact.__file__)), verified_seeds=holdout)
    driver = Path(__file__)
    qualification = dict(basis, runtime=runtime_binding(), driver_sha256=compact.digest(driver))
    shared = shared_qualification(args.base, qualification)
    proof = dict(basis, binding=current, driver_sha256=qualification['driver_sha256'],
                 shared_qualification=shared.stem)
    if certificate.is_file():
        legacy = driver.with_name('s16_compact_cross_phase_v1.py')
        legacy_proof = dict(basis, binding=current, driver_sha256=compact.digest(legacy))
        frozen = compact.read(certificate)
        if frozen != legacy_proof and (frozen != proof or not shared.is_file()):
            raise ValueError('The S16 qualification or target checkpoint has changed')
    if progress.is_file() and not certificate.is_file():
        raise ValueError('Preserve the other S16 evaluator’s work in progress')
    episodes, resets = checked_prefix(progress, current)
    if resets != anchor[:len(episodes)]:
        raise ValueError('Saved S16 initial states differ from their registered anchors')

    env = compact.make_env('S07', model, 'residual', reference, condition=args.condition,
                           pad_shaping=cfg['pad_shaping'], height_weight=cfg['height_weight'])
    compact.release_initialization_memory()
    network, _ = checkpoint_network(env, 0, .1)
    evaluator = compact.compact_evaluator(env, network)
    if not certificate.is_file():
        if shared.is_file():
            print(f'S16 {args.condition} using archived equality proof {shared.stem}', flush=True)
        else:
            source_params = read_params(source_weight, archive['binding'])
            scores, qpos = replay(evaluator, source_params, holdout, args.condition)
            if scores != archive['episodes'][:len(holdout)] or qpos != anchor[:len(holdout)]:
                raise ValueError('Compact S16 replay failed exact comparison against the archived batch')
            shared.parent.mkdir(parents=True, exist_ok=True)
            compact.save(shared, qualification, freeze=True)
            print(f'S16 {args.condition} reproduced {len(holdout)} archived episodes exactly', flush=True)
        compact.save(certificate, proof, freeze=True)
    params = read_params(weight, current)
    for start in range(len(episodes), len(seeds), compact.BATCH):
        stop = start+compact.BATCH
        batch, initial = replay(evaluator, params, seeds[start:stop], args.condition)
        if initial != anchor[start:stop] or [row['seed'] for row in batch] != seeds[start:stop]:
            raise ValueError('S16 batch changed the order or values of the frozen initial states')
        episodes.extend(batch)
        resets.extend(initial)
        compact.save(progress, dict(binding=current, initial_qpos=resets, episodes=episodes))
        print(f'S16 {args.condition} {args.step} committed {len(episodes)}/{len(seeds)}', flush=True)
    compact.save(result, dict(binding=current, initial_qpos=resets, episodes=episodes), freeze=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('--arm', choices=('residual', 'recovery'), default='residual')
    parser.add_argument('--series', choices=tuple(compact.SERIES), default='open')
    parser.add_argument('--phase', choices=(1, 2, 3), type=int, default=1)
    parser.add_argument('--condition', choices=tuple(METRICS), required=True)
    parser.add_argument('--step', choices=STEPS, type=int, required=True)
    parser.add_argument('--qualification-series', choices=tuple(compact.SERIES), default='open')
    parser.add_argument('--qualification-phase', choices=(1, 2, 3), type=int, default=1)
    parser.add_argument('--qualification-step', choices=STEPS, type=int, default=10240)
    parser.add_argument('--audit-only', action='store_true')
    options = parser.parse_args()
    if (options.series, options.phase, options.step) == (
            options.qualification_series, options.qualification_phase, options.qualification_step):
        parser.error('Use a previously committed checkpoint to qualify the target')
    main(options)
