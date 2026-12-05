"""Repeat the frozen S09 and S10 orientation studies with CPU-matched controls."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import subprocess
import sys
from time import time_ns

import numpy as np

from evaluate_s19_pose import ROOT, archived_reset_file, digest
from report_s19_cube import convergence
from report_s19_pose import STEPS, audit, read_checkpoint, verify_episodes
from run_s19_early_cube import wait_for_memory


PROJECT = ROOT.parents[1]
METHODS = ('ppo', 'guided', 'residual')


def load(path):
    return json.loads(path.read_text())


def freeze(path, packet):
    packet = json.loads(json.dumps(packet))
    if path.exists():
        if load(path) != packet:
            raise ValueError(f'Frozen report changed: {path}')
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(packet, indent=2) + '\n')
    temporary.replace(path)


def score(episodes, seeds):
    verify_episodes(episodes, seeds)
    result = dict(success30=sum(row['success30'] for row in episodes), cases=len(seeds))
    if 'full_path_success30' in episodes[0]:
        result['full_path_success30'] = sum(row['full_path_success30'] for row in episodes)
    return result


def training_evidence(run, archived, dev_seeds, *, cpu):
    config = load(run/'run_config.json')
    summary = load(run/'summary.json')
    keys = ('method', 'seed', 'evals', 'eval_count', 'eval_start', 'eval_batch', 'steps', 'std',
            'learning_rate', 'bc_updates', 'model_sha256', 'reference_sha256', 'selection_sha256',
            'dataset_sha256', 'env_config', 'physics_backend')
    if (any(config.get(key) != archived.get(key) for key in keys) or (cpu and config['backend'] != 'cpu')
            or summary['status'] != 'completed' or summary['final_step'] != STEPS[-1]):
        raise ValueError(f'Training recipe or full budget differs from the historical matrix: {run}')
    with (run/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if tuple(int(row['step']) for row in rows) != STEPS:
        raise ValueError(f'Invalid checkpoint grid: {run}')
    points, hashes = {}, {}
    for step, row in zip(STEPS, rows, strict=True):
        checkpoint = run/f'step_{step:09d}'
        panel = score(load(checkpoint/'episodes.json'), dev_seeds)
        if not np.isclose(panel['success30']/panel['cases'], float(row['success30'])):
            raise ValueError(f'Development metrics disagree with the episodes: {checkpoint}')
        points[step] = panel
        hashes[step] = digest(checkpoint/'params.pkl')
    if hashes[STEPS[-1]] != digest(run/'params.pkl'):
        raise ValueError(f'Run final weights differ from the final checkpoint: {run}')
    return dict(development=points, checkpoints=hashes, training_backend=config['backend'])


def historical(task, protocol, strata, seeds, dev_seeds):
    archive = ROOT/task
    for path, expected in {**protocol.get('source_hashes', protocol.get('hashes', {})),
                           **protocol.get('asset_hashes', {})}.items():
        if digest(PROJECT/path) != expected:
            raise ValueError(f'Frozen S09/S10 source changed: {path}')
    result = dict(train={}, test={})
    for seed in seeds:
        for method in METHODS:
            name = f'{method}_s{seed}'
            run = archive/'train'/name
            result['train'][name] = training_evidence(run, load(run/'run_config.json'), dev_seeds, cpu=False)
    for stratum, (start, count) in strata.items():
        cases = list(range(start, start+count))
        with np.load(archived_reset_file(task, stratum), allow_pickle=False) as anchor:
            np.testing.assert_array_equal(anchor['seeds'], cases)
            initial = anchor['qpos']
        root = archive/'eval'
        references = ['reference_s0', 'reference_exact_s0', 'reference_exact_quality_s0']
        if task == 'S09':
            root /= stratum
            references = ['reference']
        test = result['test'][stratum] = {}
        names = [*references, *result['train']]
        if task == 'S10':
            names.extend(f'bc_s{seed}' for seed in seeds)
        for name in names:
            run = root/name
            config = load(run/'run_config.json')
            path = run/'step_000000000'
            with np.load(path/'initial_states.npz', allow_pickle=False) as states:
                np.testing.assert_array_equal(states['seeds'], cases)
                np.testing.assert_array_equal(states['qpos'], initial)
            if name not in references:
                is_bc = name.startswith('bc_')
                train_name = name.replace('bc_', 'guided_', 1) if is_bc else name
                key = 0 if is_bc else STEPS[-1]
                weight = result['train'][train_name]['checkpoints'][key]
                if weight != config['checkpoint_sha256'] or weight != digest(path/'params.pkl'):
                    raise ValueError(f'Archived policy differs from the frozen training weights: {run}')
            test[name] = score(load(path/'episodes.json'), cases)
    return result


def script(name, *arguments, log=None):
    command = [sys.executable, '-u', str(PROJECT/'scripts'/name), *map(str, arguments)]
    if log is None:
        subprocess.run(command, cwd=PROJECT, check=True)
    else:
        with log.open('a') as stream:
            subprocess.run(command, cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def run_directory(task, root, seed, arm, first_seed):
    if seed == first_seed:
        if arm == 'recovery_R1':
            return root.parent/('recovery_s9101' if task == 'S09' else 'recovery_R1')
        prior = root.parent/'original_s9101'
        if task == 'S09' and arm == 'original' and (prior/'summary.json').is_file():
            return prior
    return root/'train'/f'{arm}_s{seed}'


def audit_mapping(task, path, arm):
    mapping = path/'s19_mapping.json'
    if arm == 'recovery_R1':
        fit = ROOT/'S19'/task/'map_R1/fit.json'
        map_hash = load(fit)['methods']['recovery']['sha256']
        meta = load(mapping)
        if (digest(fit.with_name('recovery_reference.npz')) != map_hash
                or meta['mapped_reference_sha256'] != map_hash or meta['fit_sha256'] != digest(fit)):
            raise ValueError(f'Different R1 mapping was used in training: {path}')
    elif mapping.exists():
        raise ValueError(f'Original control used a retargeted bank: {path}')


def train(task, root, protocol, seeds, dev_seeds, *, minimum_memory=None):
    study = __import__(f'run_{task.lower()}_study')
    fit = ROOT/'S19'/task/'map_R1/fit.json'
    map_hash = load(fit)['methods']['recovery']['sha256']
    if digest(fit.with_name('recovery_reference.npz')) != map_hash:
        raise ValueError('Recovery reference differs from its fit')
    first_seed = (protocol['train_seeds'] if task == 'S09' else protocol['seeds'])[0]
    new_runs = {seed: {} for seed in seeds}
    for archived, command, budget in study.jobs('train', protocol):
        cfg = load(archived/'run_config.json')
        seed, method = cfg['seed'], cfg['method']
        if seed not in seeds:
            continue
        if budget != STEPS[-1]:
            raise ValueError(f'Historical job changed its training budget: {archived}')
        for arm in (('original', 'recovery_R1') if method == 'residual' else (method,)):
            is_r1 = arm == 'recovery_R1'
            path = run_directory(task, root, seed, arm, first_seed)
            if not (path/'summary.json').is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                options = command[2:]
                options[options.index('--output')+1] = str(path)
                mode = ('--fit', fit) if is_r1 else ('--archived-control',)
                resume = ('--resume',) if (path/'s19_resume.json').is_file() else ()
                if path.exists() and not resume:
                    preserved = path.with_name(f'{path.name}.partial.{time_ns()}')
                    path.rename(preserved)
                    print('PRESERVED', preserved, flush=True)
                print(task, 'TRAIN', path.name, flush=True)
                wait_for_memory(minimum_memory, task)
                script('train_s19_pose.py', '--task', task, *mode, *resume, *options, '--allow-cpu',
                       log=path.with_suffix('.log'))
            record = training_evidence(path, cfg, dev_seeds, cpu=True)
            audit_mapping(task, path, arm)
            freeze(root/'train_audit'/f'{arm}_s{seed}.json', record)
            new_runs[seed][arm] = path
    if any(set(arms) != {'ppo', 'guided', 'original', 'recovery_R1'} for arms in new_runs.values()):
        raise ValueError('At least one training seed lacks a required CPU arm')
    return new_runs


def report_progress(task, root, strata, seeds, dev_seeds, output):
    arms = ('recovery_R1', 'original', 'ppo', 'guided')
    progress = {}
    for seed in seeds:
        training, initial = {}, None
        runs = [run_directory(task, root, seed, arm, seeds[0]) for arm in arms]
        for arm, run in zip(arms, runs, strict=True):
            receipt = root/'train_audit'/f'{arm}_s{seed}.json'
            if not receipt.is_file():
                continue
            archived_arm = 'residual' if arm in ('recovery_R1', 'original') else arm
            config = ROOT/task/'train'/f'{archived_arm}_s{seed}'/'run_config.json'
            evidence = training_evidence(run, load(config), dev_seeds, cpu=True)
            audit_mapping(task, run, arm)
            if json.loads(json.dumps(evidence)) != load(receipt):
                raise ValueError(f'Training receipt changed: {receipt}')
            for step in STEPS:
                with np.load(run/f'step_{step:09d}'/'initial_states.npz', allow_pickle=False) as states:
                    np.testing.assert_array_equal(states['seeds'], dev_seeds)
                    if initial is None:
                        initial = states['qpos']
                    np.testing.assert_array_equal(states['qpos'], initial)
            rates = [row['success30']/row['cases'] for row in evidence['development'].values()]
            training[arm] = dict(**evidence, curve=convergence(np.asarray(STEPS), np.asarray(rates), .75))
        heldout = audit(root/'heldout', task, [run.name for run in runs], list(strata),
                        allow_partial=True, include_learning_contrasts=True, pool_directions=(task == 'S09'))
        if any(identity['training_backend'] != 'cpu' or identity['evaluation_backend'] != 'cpu'
               or identity['training_seed'] != seed for identity in heldout['arms'].values()):
            raise ValueError(f'Unexpected independent test backend or training seed: {seed}')
        receipts = {run.name: training[arm]['checkpoints'] for arm, run in zip(arms, runs, strict=True)
                    if arm in training}
        for stratum in heldout['strata'].values():
            for name, curve in stratum['curves'].items():
                for step, point in curve['points'].items():
                    checked_reset = ('max_archived_qpos_delta' in point
                                     or (task == 'S10' and 's10_cpu_case_file_sha256' in point))
                    if (not checked_reset
                            or point['checkpoint_sha256'] != receipts.get(name, {}).get(step)
                            or (task == 'S10' and 'full_path_success30' not in point)):
                        raise ValueError(f'Independent panel lacks matching training or reset evidence: {name}/{step}')
        progress[seed] = dict(training=training, heldout=heldout)
    counts = dict(verified_training=sum(len(row['training']) for row in progress.values()),
                  expected_training=len(arms)*len(seeds),
                  verified_heldout=sum(row['heldout']['verified_panels'] for row in progress.values()),
                  expected_heldout=sum(row['heldout']['expected_panels'] for row in progress.values()))
    temporary = output.with_name(f'{output.name}.{time_ns()}.tmp')
    temporary.write_text(json.dumps(dict(task=task, **counts, seeds=progress), indent=2)+'\n')
    temporary.replace(output)
    print(task, counts, flush=True)


def average_curves(seed_curves, metric, curve_key):
    rates = np.asarray([[point[metric]/point['cases'] for point in curve['points'].values()]
                        for curve in seed_curves.values()])
    mean = rates.mean(axis=0)
    return dict(mean_by_step=dict(zip(STEPS, mean.tolist(), strict=True)),
                mean_curve=convergence(np.asarray(STEPS), mean, .75),
                sustained_75_by_training_seed={seed: curve[curve_key]['first_confirmed_step']
                                               for seed, curve in seed_curves.items()})


def evaluate_seed(task, root, strata, seed, arms, *, minimum_memory=None, published_s10=False):
    common = ['--task', task, '--strata', *strata,
              '--published-s10-resets' if published_s10 else '--verify-archived-resets']
    if task == 'S10':
        common += ['--full-path-audit']
    ordered = [arms[arm] for arm in ('recovery_R1', 'original', 'ppo', 'guided')]
    directory = root/'heldout'
    report = root/f'paired_s{seed}.json'
    if not report.is_file():
        print(task, 'EVALUATE', seed, flush=True)
        wait_for_memory(minimum_memory, task)
        script('evaluate_s19_pose.py', *common, '--output', directory, '--steps', *STEPS, '--run', *ordered)
    results = audit(directory, task, [path.name for path in ordered], list(strata),
                    pool_directions=(task == 'S09'))
    freeze(report, results)
    return results


def summarize(task, root, strata, runs, studies, *, minimum_memory=None, published_s10=False):
    protocol_hash = digest(ROOT/task/'protocol.json')
    aggregate = {}
    for stratum in strata:
        aggregate[stratum] = {}
        for arm in ('recovery_R1', 'original', 'ppo', 'guided'):
            seed_curves = {seed: study['strata'][stratum]['curves'][runs[seed][arm].name]
                           for seed, study in studies.items()}
            scores = dict(success30=average_curves(seed_curves, 'success30', 'curve'))
            if task == 'S10':
                scores['full_path_success30'] = average_curves(seed_curves, 'full_path_success30', 'full_path_curve')
            aggregate[stratum][arm] = scores
    arms = next(iter(runs.values()))
    reference = root/'heldout_reference'
    common = ['--task', task, '--strata', *strata,
              '--published-s10-resets' if published_s10 else '--verify-archived-resets']
    if task == 'S10':
        common += ['--full-path-audit']
    wait_for_memory(minimum_memory, task)
    script('evaluate_s19_pose.py', *common, '--output', reference, '--steps', 0, '--reference-only',
           '--run', arms['original'], arms['recovery_R1'])
    results = {}
    for stratum, (start, count) in strata.items():
        seeds = list(range(start, start+count))
        _, baseline, _, _ = read_checkpoint(root/'heldout', arms['original'].name, 0, task, stratum, seeds, protocol_hash)
        results[stratum] = {}
        for arm in ('original', 'recovery_R1'):
            name = arms[arm].name
            row, initial, _, _ = read_checkpoint(reference, name, 0, task, stratum, seeds, protocol_hash)
            if initial != baseline:
                raise ValueError(f'Reference-only control reset differs from the CPU comparison: {name}')
            results[stratum][arm] = row
    return dict(cpu=studies, mean_over_training_seeds=aggregate, reference_only=results)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('S09', 'S10'), required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audit-only', action='store_true')
    mode.add_argument('--report-only', type=Path, metavar='OUTPUT')
    parser.add_argument('--minimum-memory-kib', type=int)
    parser.add_argument('--published-s10-history', action='store_true',
                        help='Check released physical records and enforce byte-identical prior S10 CPU cases')
    args = parser.parse_args()
    if args.published_s10_history and args.task != 'S10':
        parser.error('Published S10 history requires --task S10')
    if args.minimum_memory_kib is not None and args.minimum_memory_kib <= 0:
        parser.error('Available memory threshold must be positive')
    task = args.task
    protocol = load(ROOT/task/'protocol.json')
    if task == 'S09':
        strata, seeds, dev_seeds = protocol['test_strata'], protocol['train_seeds'], protocol['development_seeds']
    else:
        strata, seeds, dev_seeds = {'aligned': protocol['test']}, protocol['seeds'], list(range(
            protocol['development'][0], sum(protocol['development'])))
    root = ROOT/'S19'/task/'formal'
    if args.report_only:
        report_progress(task, root, strata, seeds, dev_seeds, args.report_only)
        return
    if args.published_s10_history:
        from s19_s10_release_history import published_history
        archive = published_history(protocol)
    else:
        archive = historical(task, protocol, strata, seeds, dev_seeds)
    print(task, 'audited archive panels', sum(len(row) for row in archive['test'].values()), flush=True)
    if args.audit_only:
        return
    freeze(root/('published_archive.json' if args.published_s10_history else 'archive.json'), archive)
    runs, studies = {}, {}
    for seed in seeds:
        runs[seed] = train(task, root, protocol, [seed], dev_seeds, minimum_memory=args.minimum_memory_kib)[seed]
        studies[seed] = evaluate_seed(task, root, strata, seed, runs[seed], minimum_memory=args.minimum_memory_kib,
                                     published_s10=args.published_s10_history)
    freeze(root/'complete.json', summarize(task, root, strata, runs, studies, minimum_memory=args.minimum_memory_kib,
                                        published_s10=args.published_s10_history))


if __name__ == '__main__':
    main()
