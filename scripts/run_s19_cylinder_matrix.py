"""Resume the historical cylinder studies with R1 and paired controls."""

from argparse import ArgumentParser, Namespace
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from report_orca_suite import bootstrap_interval, sign_flip_pvalue
from report_s19_cube import convergence
from report_s19_s02 import case_scores, completed_points, initial_states
from run_s19_cube_matrix import CYLINDER, RAW_CYLINDER, TRANSFER_CYLINDER, ROOT, RUNNER, SUITE, execute, recipes
from run_s19_early_cube import wait_for_memory


STUDIES = {'cylinder_s02': CYLINDER, 'cylinder_raw': RAW_CYLINDER, 'cylinder_transfer': TRANSFER_CYLINDER}
ARM = {'ppo': 'pure', 'residual': 'original', 'bc': 'guided',
       'guided': 'guided', 'linear': 'linear', 'unrefined': 'unrefined'}
ANCHOR = {'video': 'original', 'linear': 'linear', 'unrefined': 'unrefined'}
NOMINAL = 'B0_nominal'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def frozen(study):
    root = STUDIES[study]
    manifest = root/'protocol.json'
    doc = read(manifest)
    if study == 'cylinder_s02':
        rows = [(ROOT/e['path'], e['sha256']) for e in doc['jobs'] if e['name'].startswith('eval/')]
        steps = list(range(0, doc['training_steps']+1, 40_960))
        seeds = doc['train_seeds']
    elif study == 'cylinder_raw':
        rows = [(ROOT/p, doc['frozen_sha256'][p]) for p in doc['eval_jobs']]
        steps = list(range(0, max(doc['online_budgets'])+1, doc['online_budgets'][0]))
        seeds = doc['trained_seeds']
    else:
        rows = [(ROOT/p, doc['job_sha256'][p]) for p in doc['eval_jobs']]
        steps = list(range(0, max(doc['budgets'])+1, doc['budgets'][0]))
        seeds = doc['train_seeds']
    jobs = []
    for path, expected in rows:
        if digest(path) != expected:
            raise ValueError(f'Historical job changed: {path}')
        jobs.append((read(path), expected))
    first = jobs[0][0]
    tests = list(range(first['eval_start'], first['eval_start']+first['eval_count']))
    if any(job['eval_start'] != tests[0] or job['eval_count'] != len(tests) for job, _ in jobs):
        raise ValueError('Historical test panel does not use one common set of initial seeds')
    return seeds, tests, steps, jobs


def expected_panels(jobs, seeds, steps):
    points = defaultdict(set)
    for job, _ in jobs:
        method, condition = job['method'], job['benchmark']
        if method == 'zero':
            arm, seed, step, gain = ANCHOR[job.get('variant', 'video')], seeds[0], 0, 0.
        else:
            arm, seed = ARM[method], job['seed']
            step = 0 if method == 'bc' else job.get('budget', steps[-1])
            gain = job.get('residual_gain', 1.)
        points[seed, arm, gain].add((condition, step))
        if arm == 'original':
            points[seed, 'recovery_R1', gain].add((condition, step))
    for (_, _, gain), values in points.items():
        if gain == 1.:
            values.update((NOMINAL, step) for step in steps)
    return points


def archived_results(jobs, cases, *, released_resets=None):
    outcome, resets = {}, {}
    for job, expected in jobs:
        run = ROOT/job['output']
        summary = read(run/'summary.json')
        config = read(run/'run_config.json')
        step = run/'step_000000000'
        if (summary['status'] != 'completed' or summary['job_sha256'] != expected
                or config['job_sha256'] != expected or config['seed'] != job['seed']
                or config['method'] != job['method']):
            raise ValueError(f'Historical run differs from the registered result: {run}')
        if job.get('checkpoint') and digest(ROOT/job['checkpoint']) != config['checkpoint_sha256']:
            raise ValueError(f'Historical weight differs from registered evaluation: {run}')
        scores = case_scores(step/'episodes.json', cases)
        if not np.isclose(scores.mean(), summary['last']):
            raise ValueError(f'Archived case scores differ from the archived summary: {run}')
        outcome[job['output']] = int(scores.sum())
        if released_resets is not None and not (step/'initial_states.npz').is_file():
            continue
        with np.load(step/'initial_states.npz', allow_pickle=False) as data:
            qpos = data['qpos']
            condition = job['benchmark']
            if data['seeds'].tolist() != cases or not np.array_equal(resets.setdefault(condition, qpos), qpos):
                raise ValueError(f'Historical initial states differ within the same condition: {run}')
    if released_resets is not None:
        for condition, old in resets.items():
            np.testing.assert_allclose(old, released_resets[condition], atol=1e-7, rtol=0)
        resets = released_resets
    return outcome, resets


def panels(seed_root, arm, gain, points):
    conditions_by_steps = defaultdict(list)
    for condition in sorted({c for c, _ in points}):
        conditions_by_steps[tuple(sorted(s for c, s in points if c == condition))].append(condition)
    for index, (steps, conditions) in enumerate(conditions_by_steps.items()):
        output = seed_root/f'heldout_{arm}_gain{gain:g}_{index}'
        yield output, conditions, list(steps)


def mapping_cost(root):
    path = root/'map_R1/fit.json'
    if not path.exists():
        return None
    fit = read(path)
    result = {}
    for split in ('train', 'validation'):
        cost = 0
        for name, expected in fit[f'{split}_label_sha256'].items():
            labels = ROOT/name
            if digest(labels/'labels.jsonl') != expected:
                raise ValueError(f'Frozen mapping labels changed: {labels}')
            cost += read(labels/'complete.json')['simulator_control_steps']
        result[split] = cost
    return dict(fit_sha256=digest(path), **result)


def training_progress(root, study, seeds):
    results, resets = {}, {}
    for arm, recipe in recipes(study, seeds):
        seed = recipe['seed']
        run = root/'repeats'/f's{seed}'/arm
        metrics = run/'metrics.csv'
        if not metrics.is_file():
            continue
        config = read(run/'run_config.json')
        interval = recipe.get('interval', 40960)
        source = STUDIES[study]/'inputs'
        model = ROOT/recipe.get('model', source/'model.xml')
        reference = ROOT/recipe.get('reference', source/'reference.npz')
        if arm == 'recovery_R1':
            fit = root/'map_R1/fit.json'
            reference = fit.with_name('recovery_reference.npz')
            if read(fit)['methods']['recovery']['ref_sha256'] != digest(reference):
                raise ValueError(f'The fitted cylindrical reference changed: {reference}')
        keys = ('seed', 'steps', 'method', 'std', 'learning_rate', 'shaping', 'eval_start', 'eval_count')
        for option in ('height_weight', 'bc_updates'):
            if option in recipe:
                keys += (option,)
        if (any(config[key] != recipe[key] for key in keys) or config['task'] != study
                or config['checkpoint_interval'] != interval or config['backend'] != 'cpu'
                or config['variant'] != recipe.get('variant', 'video')
                or config['model_sha256'] != digest(model) or config['reference_sha256'] != digest(reference)
                or digest(ROOT/config['model']) != config['model_sha256']
                or digest(ROOT/config['reference']) != config['reference_sha256']):
            raise ValueError(f'Saved cylinder training differs from its archived recipe: {run}')
        if arm == 'guided':
            dataset = ROOT/recipe.get('dataset', source/'demos/trajectories.npz')
            if config['dataset_sha256'] != digest(dataset) or digest(ROOT/config['dataset']) != config['dataset_sha256']:
                raise ValueError(f'BC dataset differs from the registered demonstration bank: {run}')
        if arm == 'unrefined':
            if (config['raw_reference_sha256'] != digest(source/'unrefined.npz')
                    or digest(ROOT/config['raw_reference']) != config['raw_reference_sha256']):
                raise ValueError(f'Unrefined control did not use the archived raw reference: {run}')
        cases = list(range(config['eval_start'], config['eval_start']+config['eval_count']))
        if config['eval_seeds'] != cases:
            raise ValueError(f'Development seeds differ from the frozen protocol: {run}')
        expected = list(range(0, config['steps']+1, interval))
        with metrics.open() as handle:
            rows = list(csv.DictReader(handle))
        steps = [int(row['step']) for row in rows]
        if not steps or steps != expected[:len(rows)]:
            raise ValueError(f'Training checkpoints differ from the registered grid: {run}')
        summary = run/'summary.json'
        complete = summary.is_file()
        if complete:
            saved = read(summary)
            if saved['status'] != 'completed' or saved['final_step'] != expected[-1] or steps != expected:
                raise ValueError(f'Missing development points in a completed training run: {run}')
        counts, weight_hashes = {}, {}
        for step, row in zip(steps, rows, strict=True):
            folder = run/f'step_{step:09d}'
            scores = case_scores(folder/'episodes.json', cases)
            if not np.isclose(scores.mean(), float(row['clean_success30'])):
                raise ValueError(f'Development logs disagree with the case scores: {folder}')
            initial = initial_states(folder/'initial_states.npz', cases)
            np.testing.assert_array_equal(initial, resets.setdefault(tuple(cases), initial))
            counts[step] = int(scores.sum())
            weight_hashes[step] = digest(folder/'params.pkl')
        results[f'{arm}/s{seed}'] = dict(complete=complete, expected_steps=expected, dev_cases=len(cases),
             successes=counts, checkpoint_sha256=weight_hashes, durable_ppo_state=(run/'ppo_state.pkl').is_file())
    return results


def report(root, study, points, cases, steps, seeds, archive, archived_resets, *, exact_cpu_starts=False):
    result, observed, rates, cpu_resets = {}, {}, {}, {}
    for (seed, arm, gain), needed in points.items():
        run_root = root/'repeats'/f's{seed}'
        run = run_root/arm
        collected = {}
        for directory, conditions, checkpoints in panels(run_root, arm, gain, needed):
            block = completed_points(directory, checkpoints, conditions, cases, residual_gain=gain)
            if not block:
                continue
            protocol = read(directory/'protocol.json')
            config = read(run/'run_config.json')
            if (Path(protocol['run']).resolve() != run or protocol['task'] != study
                    or protocol['model_sha256'] != config['model_sha256']
                    or protocol['reference_sha256'] != digest(Path(config['reference']))
                    or protocol['training_backend'] != 'cpu' or protocol['evaluation_backend'] != 'cpu'):
                raise ValueError(f'Wrong model, reference or evaluation backend: {directory}')
            for (condition, step), scores in block.items():
                with np.load(directory/f'{condition}_step_{step:09d}_initial.npz', allow_pickle=False) as data:
                    initial = data['qpos']
                    initial_error = np.max(np.abs(initial - archived_resets[condition]))
                    if data['seeds'].tolist() != cases or initial_error > (0 if exact_cpu_starts else 1e-7) or not np.isfinite(initial_error):
                        raise ValueError(f'Initial state differs from archived pairing: {directory}')
                    np.testing.assert_array_equal(initial, cpu_resets.setdefault(condition, initial))
                episodes = read(directory/f'{condition}_step_{step:09d}.json')
                invalid = sum(ep['physics_invalid'] for ep in episodes)
                collected[condition, step] = dict(successes=int(scores.sum()), numerical_invalid=invalid,
                                                 upper_successes=int(scores.sum())+invalid)
                observed[seed, arm, gain, condition, step] = scores
        key = f'{arm}/s{seed}/gain{gain:g}'
        result[key] = dict(complete=set(collected) == needed,
                           checkpoints={f'{condition}/{step}': record
                                        for (condition, step), record in collected.items()})
        if gain == 1. and all((NOMINAL, step) in collected for step in steps):
            values = np.array([collected[NOMINAL, step]['successes']/len(cases) for step in steps])
            rates[arm, seed] = convergence(np.array(steps), values, .75)
            result[key]['nominal_convergence'] = rates[arm, seed]
    comparisons = {}
    for (_, arm, gain, condition, step) in observed:
        if arm == 'recovery_R1':
            continue
        key = f'{arm}/gain{gain:g}/{condition}/{step}'
        if key in comparisons:
            continue
        paired = [s for s in seeds if (s, arm, gain, condition, step) in observed
                  and (s, 'recovery_R1', gain, condition, step) in observed]
        if not paired:
            continue
        delta = np.stack([observed[s, 'recovery_R1', gain, condition, step]-observed[s, arm, gain, condition, step]
                          for s in paired])
        comparisons[key] = dict(seeds=paired, difference=float(delta.mean()),
                                crossed_bootstrap_95=bootstrap_interval(delta) if len(paired) > 1 else None,
                                seed_test_p=sign_flip_pvalue(delta.mean(axis=1)) if paired == seeds else None)
    convergence_pairs, curve_effects = {}, {}
    for (arm, seed), control in rates.items():
        if arm == 'recovery_R1' or ('recovery_R1', seed) not in rates:
            continue
        mapped = rates['recovery_R1', seed]
        a, b = mapped['first_confirmed_step'], control['first_confirmed_step']
        convergence_pairs.setdefault(arm, {})[seed] = dict(
            recovery_first_confirmed_step=a, control_first_confirmed_step=b,
            paired_steps=a-b if a is not None and b is not None else None,
            paired_normalized_auc=mapped['auc']-control['auc'],
            paired_normalized_auc_above_initial=(mapped['auc']-mapped['first'])-(control['auc']-control['first']))
    for arm, comparisons_by_seed in convergence_pairs.items():
        pairs = [np.stack([observed[seed, 'recovery_R1', 1., NOMINAL, step]
                          -observed[seed, arm, 1., NOMINAL, step] for step in steps])
                 for seed in comparisons_by_seed]
        delta = np.stack(pairs)
        area = np.trapezoid(delta, steps, axis=1)/steps[-1]
        curve_effects[arm] = dict(seeds=list(comparisons_by_seed),
            **{name: dict(difference=float(values.mean()),
                          crossed_bootstrap_95=bootstrap_interval(values) if len(delta) > 1 else None)
               for name, values in (('auc', area), ('auc_above_initial', area-delta[:, 0]))})
    return dict(complete=all(record['complete'] for record in result.values()),
                frozen_protocol_sha256=digest(STUDIES[study]/'protocol.json'), cases_per_checkpoint=len(cases),
                training_seeds=seeds, convergence_steps=steps, mapped_label_control_steps=mapping_cost(root),
                verified_heldout_panels=len(observed), expected_heldout_panels=sum(map(len, points.values())),
                development_training=training_progress(root, study, seeds),
                verified_archived_endpoints=archive, cpu_reruns=result, paired_checkpoint_differences=comparisons,
                paired_nominal_convergence=convergence_pairs, paired_nominal_curve_effects=curve_effects)


def run_seed(root, study, seed, points, cases, minimum_memory=None):
    execution = Namespace(output=root/'repeats', suite=study, reference=root/'map_R1/recovery_reference.npz',
                          retry_interrupted=True)
    training = dict(recipes(study, [seed]))
    seed_root = execution.output/f's{seed}'
    primary = ('recovery_R1', 'original')
    controls = tuple(arm for arm in training if arm not in primary)
    for arms in (primary, controls):
        pending = []
        for arm in arms:
            if not (seed_root/arm/'summary.json').is_file():
                print(study, seed, arm, 'TRAIN', flush=True)
                wait_for_memory(minimum_memory, study)
            print(*execute(execution, arm, training[arm]), flush=True)
            for (number, candidate, gain), needed in points.items():
                if (number, candidate) == (seed, arm):
                    pending.extend((arm, gain, *panel) for panel in panels(seed_root, arm, gain, needed))
        pending.sort(key=lambda panel: not (panel[1] == 1. and NOMINAL in panel[3]))
        for arm, gain, directory, conditions, steps in pending:
            if (directory/'complete.json').exists():
                continue
            command = [RUNNER, ROOT/'scripts/evaluate_s19_cube.py', '--task', study, '--save-initial-states',
                       '--resume', '--run', seed_root/arm, '--output', directory, '--seed-start', cases[0],
                       '--count', len(cases), '--benchmarks', *conditions, '--steps', *steps,
                       '--residual-gain', gain]
            wait_for_memory(minimum_memory, study)
            subprocess.run(list(map(str, command)), cwd=ROOT, check=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=tuple(STUDIES), required=True)
    parser.add_argument('--audit-only', action='store_true', help='Validate the archive and record existing coverage')
    parser.add_argument('--minimum-memory-kib', type=int)
    parser.add_argument('--published-history', action='store_true',
                        help='Use original physical episodes and GPU-cross-checked December 4 CPU reset arrays')
    args = parser.parse_args()
    if args.published_history and args.study != 'cylinder_s02':
        parser.error('The published reset comparison covers cylinder_s02 only')
    if args.minimum_memory_kib is not None and args.minimum_memory_kib <= 0:
        parser.error('Available memory threshold must be positive')
    root = SUITE/'S19'/args.study
    root.mkdir(parents=True, exist_ok=True)
    seeds, cases, steps, jobs = frozen(args.study)
    points = expected_panels(jobs, seeds, steps)
    released = None
    if args.published_history:
        from s19_published_history import EVIDENCE, cpu_anchors
        released = cpu_anchors(args.study)
    archive, archived_resets = archived_results(jobs, cases, released_resets=released)
    if released is not None and archive != read(EVIDENCE)['tasks'][args.study]['historical_counts']:
        raise ValueError('Historical per-case outcomes disagree with the December 4 audit')
    failed = []
    for seed in ([None] if args.audit_only else seeds):
        if seed is not None:
            try:
                run_seed(root, args.study, seed, points, cases, args.minimum_memory_kib)
            except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
                print(f'INCOMPLETE {args.study} seed {seed}: {error}', flush=True)
                failed.append(seed)
        summary = report(root, args.study, points, cases, steps, seeds, archive, archived_resets,
                         exact_cpu_starts=args.published_history)
        if args.published_history:
            summary['historical_source'] = 'original physical episodes and GPU-cross-checked December 4 CPU resets'
        path = root/'matched_matrix.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(summary, indent=2)+'\n')
        temporary.replace(path)
    print(f'{args.study} verified {len(archive)} historical panels and '
          f'{summary["verified_heldout_panels"]}/{summary["expected_heldout_panels"]} matched held-out panels',
          flush=True)
    if failed:
        raise RuntimeError(f'{args.study} incomplete for training seeds {failed}')


if __name__ == '__main__':
    main()
