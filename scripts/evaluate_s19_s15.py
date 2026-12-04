"""Freeze and replay the registered S15 comparisons for all S19 controller arms."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
from pathlib import Path
import time
from zipfile import ZIP_LZMA, ZipFile

import numpy as np

from evaluate_s15_registered import checkpoint_steps, curves, locked_evaluation, transfer
from run_s15_registered import ROOT, digest, validate_completed
from run_s19_s15_matrix import ARMS, load_archive, reference_aliases
from s19_ppo_resume import instrument


SUITE = ROOT/'artifacts/orca_benchmark_suite'
OUTPUT = SUITE/'S19/S15'
FIT = SUITE/'S19/S14/map_R1/fit.json'
STAGED_INPUT = SUITE/'S14/contact_v2_inputs'
MAPPED = ('recovery', 'nominal')
TRACE_RETENTION = dict(episodes=64, preview_indices=[0, 16, 32, 48], hash='sha256', hash_order='C')


def locked_history():
    validator, _ = instrument(locked_evaluation, (), load_frozen=load_archive)
    return validator()


def selected_jobs(archive, repeat, arm):
    method = 'residual' if arm in MAPPED else arm
    jobs = {name: job for name, job in archive['jobs'].items()
            if job['method'] == method and job['repeat'] == repeat}
    if {job['stage'] for job in jobs.values()} != {'base', 'adapt'} or len(jobs) != 2:
        raise ValueError('Archived S15 recipe does not include both stages')
    return jobs


def bind_run(run, job, arm, fit):
    validate_completed(run, job)
    config = json.loads((run/'run_config.json').read_text())
    arguments = job['args'][1:]
    options = dict(zip(arguments[::2], arguments[1::2]))
    for key in ('steps', 'evals', 'eval_count', 'eval_start', 'seed', 'learning_rate', 'std',
                'pad_shaping', 'height_weight'):
        if float(config[key]) != float(options['--'+key.replace('_', '-')]):
            raise ValueError(f'Different registered recipe field {key}: {run}')
    if config['s15']['critic_lr'] != float(options['--critic-lr']):
        raise ValueError(f'Different registered critic learning rate: {run}')
    if config['backend'] != 'cpu' or config['s15']['train_condition'] != options.get('--train-condition', 'nominal'):
        raise ValueError(f'Unexpected training backend or domain: {run}')
    reference, model = digest(STAGED_INPUT/'reference.npz'), digest(STAGED_INPUT/'model.xml')
    fit_sha = None
    if arm in MAPPED:
        record = json.loads(fit.read_text())
        if (record['task'] != 'S07' or record['model_sha256'] != model
                or record['source_sha256'] != reference):
            raise ValueError('S15 comparison is bound to a different contact-v2 mapping')
        reference = record['methods'][arm]['ref_sha256']
        fit_sha = digest(fit)
    source = Path(config['input'])
    if (config['reference_sha256'] != reference or digest(source/'reference.npz') != reference
            or model != config['model_sha256'] or digest(source/'model.xml') != model):
        raise ValueError(f'Frozen model or reference changed for {run}')
    if '--dataset' in options and (config.get('dataset_sha256') != digest(ROOT/options['--dataset'])
                                   or config['bc_updates'] != int(options['--bc-updates'])):
        raise ValueError(f'The BC initialization used different data or a different supervised budget: {run}')
    parent = config['s15']['parent_checkpoint']
    if job['stage'] == 'adapt':
        checkpoint = run.parent/'base'/'step_000163840/params.pkl'
        if Path(parent).resolve() != checkpoint.resolve() or digest(checkpoint) != config['s15']['parent_sha256']:
            raise ValueError(f'The adaptation has an unexpected frozen base: {run}')
    if job['stage'] == 'base' and parent is not None:
        raise ValueError(f'A registered base run starts without an adaptation parent: {run}')
    steps = checkpoint_steps(job['stage'])
    return dict(fit_sha256=fit_sha, source_reference_sha256=digest(STAGED_INPUT/'reference.npz'),
                config_sha256=digest(run/'run_config.json'), summary_sha256=digest(run/'summary.json'),
                parent_sha256=config['s15']['parent_sha256'],
                checkpoint_sha256={str(s): digest(run/f'step_{s:09d}/params.pkl') for s in steps})


def bind_comparison(archive, history_lock, fit):
    runs = {}
    aliases = reference_aliases(fit)
    for repeat in (1, 2, 3):
        for arm in ARMS:
            root = OUTPUT/'repeats'/f'r{repeat}'/aliases.get(arm, arm)
            jobs = selected_jobs(archive, repeat, arm)
            runs[f'r{repeat}/{arm}'] = {name: bind_run(root/job['stage'], job, arm, fit) for name, job in jobs.items()}
    return dict(archived_evaluation_lock_sha256=history_lock, seeds=archive['heldout_seeds'],
                evaluator_sha256=digest(Path(__file__)), fit_sha256=digest(fit),
                reference_aliases=aliases, trajectory_retention=TRACE_RETENTION, comparisons=runs)


def comparison_path():
    return OUTPUT/'comparison_protocol.json'


def array_sha256(array):
    return sha256(memoryview(np.ascontiguousarray(array)).cast('B')).hexdigest()


def save_trajectory(path, **arrays):
    """After full scoring, retain fixed previews and a receipt for every trace."""
    indices = TRACE_RETENTION['preview_indices']
    fields = {}
    with ZipFile(path, 'w', compression=ZIP_LZMA) as archive:
        for name, array in arrays.items():
            data = np.asarray(array)
            if data.ndim < 2 or data.shape[0] != TRACE_RETENTION['episodes'] or data.dtype.hasobject:
                raise ValueError(f'S15 requires a typed, complete trajectory field: {name}')
            previews = data[indices]
            fields[name] = dict(shape=list(data.shape), dtype=data.dtype.str,
                                episode_sha256=[array_sha256(row) for row in data])
            with archive.open(f'{name}.npy', 'w', force_zip64=True) as stream:
                np.lib.format.write_array(stream, previews, allow_pickle=False)
    record = dict(**TRACE_RETENTION, preview_sha256=trajectory_digest(path), fields=fields)
    path.with_suffix('.receipt.json').write_text(json.dumps(record)+'\n')


def verify_trajectory_receipt(path, preview_sha):
    receipt = json.loads(path.with_suffix('.receipt.json').read_text())
    if ({key: receipt[key] for key in TRACE_RETENTION} != TRACE_RETENTION
            or receipt['preview_sha256'] != preview_sha):
        raise ValueError(f'S15 trace receipt does not describe the frozen preview: {path}')
    indices = TRACE_RETENTION['preview_indices']
    with np.load(path, allow_pickle=False) as archive:
        if not archive.files or set(archive.files) != set(receipt['fields']):
            raise ValueError(f'S15 trace receipt has different array fields: {path}')
        for name in archive.files:
            preview = archive[name]
            field = receipt['fields'][name]
            hashes = field['episode_sha256']
            if (field['shape'] != [TRACE_RETENTION['episodes'], *preview.shape[1:]]
                    or field['dtype'] != preview.dtype.str or len(preview) != len(indices)
                    or len(hashes) != TRACE_RETENTION['episodes']
                    or any(len(h) != 64 or not all(c in '0123456789abcdef' for c in h) for h in hashes)
                    or any(array_sha256(row) != hashes[index]
                           for row, index in zip(preview, indices, strict=True))):
                raise ValueError(f'S15 trace receipt does not match field {name}: {path}')


def trajectory_digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def evaluate_curve(engine):
    evaluate, _ = instrument(engine.main, (
        ('np.savez_compressed(directory/"trajectories.npz", **trace)',
         'save_trajectory(directory/"trajectories.npz", **trace)'),
        ('trajectory_sha256=digest(directory/"trajectories.npz")',
         'trajectory_sha256=trajectory_digest(directory/"trajectories.npz")'),
    ), save_trajectory=save_trajectory, trajectory_digest=trajectory_digest)
    evaluate()


def completed(directory, manifest, step, task, seeds):
    result = directory/'summary.json'
    if not result.is_file():
        return False
    try:
        summary = json.loads(result.read_text())
    except json.JSONDecodeError:
        # The historical evaluator wrote completion markers without an atomic rename.
        return False
    config = json.loads((directory/'config.json').read_text())
    if (summary['status'] != 'completed' or summary['training_updates'] != 0
            or config['backend'] != 'cpu' or config['seeds'] != seeds
            or config['evaluation_lock_sha256'] != manifest['lock_sha256']):
        raise ValueError(f'Unexpected completed held-out result: {directory}')
    weights = manifest['checkpoint_sha256'][str(step)]
    if task == 'transfer':
        targets = [(directory, 'clean_multi_event_success', summary['rows'][0])]
        if (config['checkpoint_sha256'] != weights or config['schedule'] != 'triple6'
                or len(summary['rows']) != 1):
            raise ValueError(f'Transfer binds the wrong weight: {directory}')
    else:
        if config['checkpoint_steps'] != [step] or config['config_sha256'] != manifest['config_sha256']:
            raise ValueError(f'Unexpected checkpoints or run metadata: {directory}')
        targets = [(directory/f'step_{step:09d}'/row['condition'],
                    'success30' if row['condition'] == 'nominal' else 'clean_sustained_post_event_success', row)
                   for row in summary['rows']]
        if {row['condition'] for row in summary['rows']} != {'nominal', 'push960'} or len(targets) != 2:
            raise ValueError(f'Incomplete nominal and disturbance pair: {directory}')
    for folder, metric, row in targets:
        episodes = json.loads((folder/'episodes.json').read_text())
        if [item['seed'] for item in episodes] != seeds:
            raise ValueError(f'Unexpected held-out seeds: {folder}')
        trajectory = folder/'trajectories.npz'
        if task == 'curves':
            proof = json.loads((folder/'provenance.json').read_text())
            if proof['checkpoint_sha256'] != weights:
                raise ValueError(f'Curve binds the wrong weight: {folder}')
            trajectory_hash = proof['trajectory_sha256']
        else:
            trajectory_hash = (folder/'trajectory.sha256').read_text().strip()
        if trajectory_digest(trajectory) != trajectory_hash:
            raise ValueError(f'S15 trajectory differs from the completed replay: {folder}')
        verify_trajectory_receipt(trajectory, trajectory_hash)
        if (any(type(item[metric]) is not bool for item in episodes)
                or abs(sum(item[metric] for item in episodes)/len(seeds) - row[metric]) > 1e-12):
            raise ValueError(f'Stored score differs from episode outcomes: {folder}')
    return True


def evaluate(run, name, job, manifest, directory, step, task, seeds, workers):
    if completed(directory, manifest, step, task, seeds):
        return
    if directory.exists():
        directory.rename(directory.with_name(f'{directory.name}.partial.{time.time_ns()}'))
    attempt = directory.with_name(f'{directory.name}.partial.{time.time_ns()}')
    if task == 'curves':
        function, _ = instrument(curves, (
            ('str(OUT/name)', 'str(run_directory)'),
            ('str(OUT/"heldout"/name)', 'str(destination)'),
            ('engine.main()', 'evaluate_curve(engine)'),
        ), run_directory=run, destination=attempt, checkpoint_steps=lambda _: [step], evaluate_curve=evaluate_curve)
    else:
        function, _ = instrument(transfer, (
            ('directory = OUT/name', 'directory = run_directory'),
            ('output = OUT/"heldout_transfer"/name', 'output = destination'),
            ('np.savez_compressed(output/"trajectories.npz", **trace)',
             'save_trajectory(output/"trajectories.npz", **trace)'),
        ), run_directory=run, destination=attempt, save_trajectory=save_trajectory)
    function(name, job, manifest['lock_sha256'], workers)
    if task == 'transfer':
        (attempt/'trajectory.sha256').write_text(trajectory_digest(attempt/'trajectories.npz')+'\n')
    if not completed(attempt, manifest, step, task, seeds):
        raise RuntimeError(f'Held-out evaluation did not complete: {attempt}')
    attempt.rename(directory)


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--repeat', type=int, choices=(1, 2, 3))
    mode.add_argument('--freeze-comparison', action='store_true')
    mode.add_argument('--audit-archive', action='store_true')
    parser.add_argument('--arm', choices=ARMS, default='recovery')
    parser.add_argument('--fit', type=Path, default=FIT)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    import jax

    if (jax.default_backend() != 'cpu' or jax.config.jax_default_matmul_precision != 'highest'
            or jax.config.jax_pmap_shmap_merge):
        parser.error('Use the registered CPU interpreter and precision')
    archive, history_lock = locked_history()
    if args.audit_archive:
        from analyze_s15_registered import read_job, transfer_results

        count = sum(sum(values.shape[0] for values in read_job(name, job, history_lock)[0].values())
                    for name, job in archive['jobs'].items())
        transfers, _, _ = transfer_results(archive['jobs'], history_lock)
        print('Audited archived S15 curve panels:', count, 'transfer panels:', len(transfers), flush=True)
        return
    comparison = comparison_path()
    if args.freeze_comparison:
        expected = bind_comparison(archive, history_lock, args.fit)
        if comparison.exists():
            if json.loads(comparison.read_text()) != expected:
                raise ValueError('Frozen S15 comparison changed')
        else:
            temporary = comparison.with_suffix('.tmp')
            temporary.write_text(json.dumps(expected, indent=2)+'\n')
            temporary.replace(comparison)
        print('Frozen all S15 arms and both stages', len(expected['comparisons']), flush=True)
        return
    frozen = json.loads(comparison.read_text())
    aliases = reference_aliases(args.fit)
    selected = selected_jobs(archive, args.repeat, args.arm)
    root = OUTPUT/'repeats'/f'r{args.repeat}'/aliases.get(args.arm, args.arm)
    provenance = {name: bind_run(root/job['stage'], job, args.arm, args.fit)
                  for name, job in selected.items()}
    if (frozen['archived_evaluation_lock_sha256'] != history_lock or frozen['seeds'] != archive['heldout_seeds']
            or frozen['evaluator_sha256'] != digest(Path(__file__)) or frozen['fit_sha256'] != digest(args.fit)
            or frozen['reference_aliases'] != aliases
            or frozen['trajectory_retention'] != TRACE_RETENTION
            or frozen['comparisons'][f'r{args.repeat}/{args.arm}'] != provenance):
        raise ValueError('Frozen S15 held-out protocol or selected run changed')
    lock = digest(comparison)
    for name, job in selected.items():
        stage = job['stage']
        run = root/stage
        results = root/'heldout'/stage
        results.mkdir(parents=True, exist_ok=True)
        stages = [(step, 'curves', results/f'step_{step:09d}') for step in checkpoint_steps(stage)]
        stages.append((job['steps'][-1], 'transfer', results/'transfer'))
        manifest = dict(provenance[name], lock_sha256=lock)
        for step, task, directory in stages:
            evaluate(run, name, job, manifest, directory, step, task, frozen['seeds'], args.workers)
            print(stage, step, task, 'verified', flush=True)


if __name__ == '__main__':
    main()
