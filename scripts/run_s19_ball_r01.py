"""Replay the frozen S17 R01 soft-ball repair experiments with paired R1 arms."""

from argparse import ArgumentParser
import csv
from json import JSONDecodeError, dumps, loads
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import numpy as np

from report_s19_cube import convergence, paired as paired_cases
from run_s19_ball_matrix import DEFAULT_FIT, PYTHON, REFERENCE, ROOT, lock_output
from run_s19_early_cube import wait_for_memory
from run_s19_guidance_history import digest, read, save
from s17_formal_control import DEV_SEEDS
from s19_native_checkpoint import load_host_actor


ARCHIVE = REFERENCE.parent/'development/soft_repair'
OUTPUT = ROOT/'artifacts/orca_benchmark_suite/S19/ball/S17_R01'
PUSH_STD_PROOF = OUTPUT/'push_std_calibration_proof.json'
TEACHER = REFERENCE/'soft/teacher/trajectories.npz'
SEEDS = list(range(176_000, 176_064))
TRAINING = ('bc_base', 'bc_push', 'geo_direct', 'geo_direct_push', 'geo_course', 'geo_course_push')
METRICS = ('delivery', 'lifted', 'strict_hold', 'full_quality', 'sustained')


def cases(directory, conditions, seeds, *, raw=None):
    results = {}
    for condition in conditions:
        episodes = read(directory/condition/'episodes.json')
        if [row['seed'] for row in episodes] != list(seeds):
            raise ValueError(f'Unexpected original R01 test population at {directory}/{condition}')
        if raw is not None:
            raw[condition] = episodes
        for metric in METRICS:
            if any(type(row[metric]) is not bool for row in episodes):
                raise ValueError(f'Missing or invalid R01 {metric} at {directory}/{condition}')
            results[f'{condition}_{metric}'] = [row[metric] for row in episodes]
    return results


def records(directory):
    with (directory/'metrics.csv').open() as stream:
        return list(csv.DictReader(stream))


def inspect_curve(directory, job):
    rows = records(directory)
    steps = job['checkpoints']
    family = job['family']
    field, grid = ('step', 'step_{:09d}') if family == 'phase' else ('batch', 'batch_{:03d}')
    if [int(row[field]) for row in rows] != steps:
        raise ValueError(f'Unexpected R01 checkpoint grid at {directory}')
    for point, row in zip(steps, rows, strict=True):
        checkpoint = directory/grid.format(point)
        if not (checkpoint/'params.pkl').is_file():
            raise ValueError(f'Missing archived R01 policy at {checkpoint}')
        evidence = cases(checkpoint, ('nominal', 'single'), DEV_SEEDS)
        if any(sum(values) != int(row[name]) for name, values in evidence.items()):
            raise ValueError(f'R01 training scores disagree with the native episodes at {checkpoint}')
    summary = read(directory/'summary.json')
    if family == 'geometry':
        samples = job['options']['samples']
        interaction = [point*samples for point in steps]
        if [int(row['total_rollouts']) for row in rows] != interaction:
            raise ValueError(f'Incorrect R01 rollout budgets at {directory}')
    else:
        interaction = steps
    result = {}
    for key in ('nominal_delivery', 'single_sustained'):
        counts = np.array([int(row[key]) for row in rows])
        stats = convergence(np.asarray(interaction), counts/len(DEV_SEEDS), .75)
        if family == 'phase':
            old = summary[key]
            observed = (int(counts[0]), int(counts[-1]), int(counts.max()), stats['best_step'], len(DEV_SEEDS))
            if observed != tuple(old[field] for field in ('first', 'last', 'max', 'best_step', 'starts')):
                raise ValueError(f'Inconsistent R01 phase summary at {directory}')
        elif int(counts[-1]) != summary['last'][key]:
            raise ValueError(f'Inconsistent R01 geometry summary at {directory}')
        result[key] = dict(stats, counts=counts.tolist())
    return dict(unit='control_steps' if family == 'phase' else 'training_rollouts',
                x=interaction, outcomes=result)


def inspect_test(directory, conditions):
    raw = cases(directory, conditions, SEEDS)
    summary = read(directory/'summary.json')
    counts = {name:sum(values) for name,values in raw.items()}
    if summary != dict(starts=len(SEEDS), **counts):
        raise ValueError(f'R01 held-out totals disagree with the individual episodes at {directory}')
    return dict(counts=counts, episodes=raw)


def inspect_geometry_reproduction(run, archive, job):
    actual_rows = records(run)
    archived_rows = records(archive)
    result = {}
    for batch, current, historical in zip(job['checkpoints'], actual_rows, archived_rows, strict=True):
        checkpoint = f'batch_{batch:03d}'
        actual, prior = run/checkpoint, archive/checkpoint
        current_cases = cases(actual, ('nominal', 'single'), DEV_SEEDS)
        archive_cases = cases(prior, ('nominal', 'single'), DEV_SEEDS)
        return_delta = (float(current['training_mean_return'])-float(historical['training_mean_return'])
                        if batch else None)
        result[batch] = dict(weight_bytes_match=digest(actual/'params.pkl') == digest(prior/'params.pkl'),
                             action_mean_match=loads(current['action_mean']) == loads(historical['action_mean']),
                             training_mean_return_delta=return_delta,
                             development_cases_match=current_cases == archive_cases)
    return result


def historical_push_std(name, directory, parent, calibration):
    evidence = calibration[name]
    archived = next(row for row in records(directory) if int(row['batch']) == evidence['calibration_batch'])
    if (evidence['calibration_batch'] != 3 or evidence['archived_metrics_sha256'] != digest(directory/'metrics.csv')
            or evidence['parent_sha256'] != digest(ARCHIVE/parent)
            or evidence['action_mean'] != loads(archived['action_mean'])
            or abs(evidence['observed_mean_return']-float(archived['training_mean_return'])) > 1e-8
            or not 0 < evidence['std']):
        raise ValueError(f'R01 push exploration setting was not reproduced for {name}')
    return evidence['std']


def audit(fit):
    proof = read(ARCHIVE/'verified_results.json')
    if proof['test_seeds'] != SEEDS or proof['eval_cases'] != 1152 or not proof['protocol_hash_verified']:
        raise ValueError('The original R01 test population or protocol verification changed')
    video = read(fit)
    mapping = video['methods']['recovery']['mapping']['soft_s17']
    if video['source_sha256'] != digest(REFERENCE.parent/'inputs/grasp_plan.json') or mapping != [0.,0.,.3,0.]:
        raise ValueError('R01 requires the frozen R1 soft-ball closure mapping')
    calibration = read(PUSH_STD_PROOF)
    jobs = {}
    for name in TRAINING:
        directory = ARCHIVE/name
        if name.startswith('bc'):
            config = read(directory/'run.json')
            options = {field:config[field] for field in ('seed', 'steps', 'interval', 'std', 'lr', 'push')}
            parent = str((ROOT/config['parent']).relative_to(ARCHIVE)) if config['parent'] != 'None' else None
            points = list(range(0, options['steps']+1, options['interval']))
            job = dict(kind='train', family='phase', options=options, parent=parent, checkpoints=points)
        else:
            chart = read(directory/'chart.json')
            points = [int(row['batch']) for row in records(directory)]
            push = name.endswith('_push')
            course = name == 'geo_course'
            if (chart['reset_schedule'] != ([.4,.6,.8,1.] if course else [1.])
                    or chart['samples'] != 24 or chart['push'] != push
                    or points != list(range(0, 7 if push else 13, 3))):
                raise ValueError(f'Archived R01 geometry recipe differs at {directory}')
            parent = f"{name.removesuffix('_push')}/batch_012/params.pkl" if push else None
            if parent and read(directory/'summary.json')['first']['action_mean'] != read(
                    ARCHIVE/name.removesuffix('_push')/'summary.json')['last']['action_mean']:
                raise ValueError(f'Archived R01 geometry parent changed at {directory}')
            std = historical_push_std(name, directory, parent, calibration) if push else .85
            options = dict(seed=chart['seed'], batches=points[-1], samples=chart['samples'],
                           interval=points[1], course=course, push=push, std=std)
            job = dict(kind='train', family='geometry', options=options, parent=parent, checkpoints=points)
        job['archived'] = inspect_curve(directory, job)
        jobs[name] = job
    for directory in sorted(ARCHIVE.iterdir()):
        if not directory.name.endswith(('_heldout', '_effective_friction')):
            continue
        config = read(directory/'run.json')
        path = ROOT/config['parent']
        if config['test_seeds'] != SEEDS or (config.get('parent_sha256') and digest(path) != config['parent_sha256']):
            raise ValueError(f'Archived R01 held-out config differs at {directory}')
        conditions = config.get('conditions', ['nominal', 'single', 'compound'])
        result = inspect_test(directory, conditions)
        jobs[directory.name] = dict(kind='evaluate', family='phase', options={'conditions': conditions},
                                    parent=str(path.relative_to(ARCHIVE)), archived=result['counts'])
    if sum(len(job['options'].get('conditions', [])) for job in jobs.values()) != 20 or len(jobs) != 14:
        raise ValueError('R01 archive must have six training jobs and eight held-out jobs')
    for job in jobs.values():
        if job['parent'] and (Path(job['parent']).parts[0] not in TRAINING
                              or not (ARCHIVE/job['parent']).is_file()):
            raise ValueError('R01 parent must be an archived training checkpoint')
    return dict(jobs=jobs, fit_sha256=digest(fit), teacher_sha256=digest(TEACHER), heldout_cases=SEEDS,
                geometry_std_source={'base': 'script default verified on the archived direct run',
                                     'push': 'reproduced archived batch 3 optimizer output and return',
                                     'push_proof_sha256': digest(PUSH_STD_PROOF)},
                archived_proof_sha256=digest(ARCHIVE/'verified_results.json'))


def load_native_actor(path):
    """Read the stored actor as arrays, without loading Brax's training runtime."""
    actor = load_host_actor(path)
    required = {'phase', 'feedback'}
    if (set(actor) not in (required | {'scale'}, required | {'action_mean'})
            or not all(isinstance(value, np.ndarray) and np.isfinite(value).all() for value in actor.values())):
        raise ValueError(f'Unexpected native actor parameters at {path}')
    return actor


def compare_phase_initial_actor(path, weights):
    actor = load_native_actor(path)
    with np.load(weights, allow_pickle=False) as saved:
        reference = {key:saved[key] for key in saved.files}
        if set(reference) != set(actor) or any(value.shape != reference[key].shape for key, value in actor.items()):
            raise ValueError(f'BC zero-step actors use different parameters at {path}')
    differences = {key:float(np.max(np.abs(value-reference[key]))) for key, value in actor.items()}
    matches = all(value.dtype == reference[key].dtype and differences[key] == 0. for key, value in actor.items())
    return dict(checkpoint_sha256=digest(path), evaluated_actor_sha256=digest(weights),
                matches_evaluated_actor=matches,
                max_absolute_parameter_differences=differences)


def replay_native_cases(run, model, actor, condition):
    """Commit each independent case as it finishes, including the first trajectory."""
    from s17_ball import BallGrasp
    from train_s17_soft_repair import condition_args, evaluate_one

    directory = run/condition
    directory.mkdir(parents=True, exist_ok=True)
    source = directory/'episodes.json'
    episodes = read(source) if source.is_file() else []
    if [row['seed'] for row in episodes] != SEEDS[:len(episodes)]:
        raise ValueError(f'Invalid R01 held-out seed prefix at {source}')
    if len(episodes) == len(SEEDS):
        return episodes
    if condition == 'compound_effective':
        from evaluate_s17_effective_friction import effective_model

        sim = effective_model(model, 'soft')
    else:
        sim = BallGrasp(model, **condition_args('soft', condition))
    for seed in SEEDS[len(episodes):]:
        episode, trajectory = evaluate_one(sim, condition, seed, actor, seed == SEEDS[0])
        if trajectory is not None:
            np.savez_compressed(directory/f'trajectory_{seed}.npz', **trajectory)
        episodes.append(loads(dumps(episode, default=lambda value: value.tolist())))
        save(source, episodes)
    return episodes


def replay_native_heldout(run, mode, options, binding, fit):
    """Run the registered actor without retaining parallel simulator processes."""
    from train_s17_soft_repair import PLAN, TEST_SEEDS, check_hand, load_plan

    conditions = options['conditions']
    parent = Path(options['parent'])
    if list(TEST_SEEDS) != SEEDS or digest(parent) != binding['parent_sha256']:
        raise ValueError('R01 held-out comparison no longer uses the registered reset set and weight')
    hand = check_hand()
    if hand != read(ARCHIVE/'hand_model.json'):
        raise ValueError('R01 held-out evaluation uses a different hand model')
    actor = load_native_actor(parent)
    model = load_plan(PLAN)
    run.mkdir(parents=True, exist_ok=True)
    save(run/'hand_model.json', hand, freeze=True)
    record = dict(options, parent_sha256=binding['parent_sha256'], test_seeds=SEEDS, mode='evaluate',
                  native_single_process=True, plan_sha256=digest(PLAN), scorer_sha256=binding['driver_sha256'],
                  fit_sha256=digest(fit))
    save(run/'run.json', record, freeze=True)
    for condition in conditions:
        episodes = replay_native_cases(run, model, actor, condition)
        print(mode, run.name, condition, 'delivery', sum(row['delivery'] for row in episodes),
              'sustained', sum(row['sustained'] for row in episodes), flush=True)
    counts = {name: sum(values) for name, values in cases(run, conditions, SEEDS).items()}
    if mode == 'recovery':
        mapping = read(parent.parents[1]/'s19_reference.json')
        if mapping['fit_sha256'] != binding['fit_sha256']:
            raise ValueError('R01 held-out actor was trained on a different R1 mapping')
        save(run/'s19_reference.json', mapping, freeze=True)
    save(run/'summary.json', dict(starts=len(SEEDS), **counts))


def run_job(mode, name, job, fit, minimum_memory):
    run = OUTPUT/mode/name
    with lock_output(run) as lock_fd:
        return run_locked_job(run, lock_fd, mode, name, job, fit, minimum_memory)


def run_locked_job(run, lock_fd, mode, name, job, fit, minimum_memory):
    config = OUTPUT/mode/f'{name}.json'
    options = dict(job['options'], workers=1, output=str(run))
    if job['parent']:
        parent = (OUTPUT/mode/job['parent']).resolve()
        options['parent'] = str(parent)
    script = 'train_s17_soft_repair.py' if job['family'] == 'phase' else 'train_s17_soft_geometric.py'
    driver = ROOT/'scripts'/script
    command = [str(PYTHON), str(driver)]
    if mode == 'recovery':
        command = [str(PYTHON), str(ROOT/'scripts/s19_ball_r01_entry.py'),
                   '--fit',str(fit),'--family',job['family']]
    if job['family'] == 'phase':
        command.append(job['kind'])
    else:
        command.append('--inline-physics')
    for key,value in options.items():
        if value is False:
            continue
        command.append('--'+key)
        if isinstance(value, list):
            command.extend(value)
        elif value is not True:
            command.append(str(value))
    config.parent.mkdir(parents=True, exist_ok=True)
    plan = dict(command=command, fit_sha256=digest(fit), driver_sha256=digest(driver),
                launcher_sha256=digest(Path(command[1])),
                parent_sha256=digest(Path(options['parent'])) if job['parent'] else None)
    save(config, plan, freeze=True)
    try:
        read(run/'summary.json')
        ready = mode == 'original' or (run/'s19_reference.json').is_file()
    except (FileNotFoundError, JSONDecodeError):
        ready = False
    if not ready:
        if (run/'complete.json').exists():
            raise ValueError(f'Previously committed R01 result is missing or invalid at {run}')
        wait_for_memory(minimum_memory, 'S17 R01 repair')
        if job['kind'] == 'evaluate':
            metadata = run/'run.json'
            if metadata.is_file() and not read(metadata).get('native_single_process'):
                run.rename(run.with_name(f'{run.name}.interrupted.{time.time_ns()}'))
            replay_native_heldout(run, mode, options, plan, fit)
        else:
            resume = job['family'] == 'geometry' and (run/'training_protocol.json').is_file()
            if run.exists() and not resume:
                run.rename(run.with_name(f'{run.name}.interrupted.{time.time_ns()}'))
            with config.with_suffix('.log').open('a') as log:
                subprocess.run(command + (['--resume'] if resume else []), cwd=ROOT,
                               stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,), check=True)
    if mode == 'recovery' and read(run/'s19_reference.json')['fit_sha256'] != digest(fit):
        raise ValueError(f'R01 run was evaluated with a different mapping at {run}')
    if read(run/'hand_model.json') != read(ARCHIVE/'hand_model.json'):
        raise ValueError(f'R01 hand definition differs at {run}')
    result = inspect_curve(run, job) if job['kind'] == 'train' else inspect_test(run, options['conditions'])
    if name == 'bc_base':
        weights = OUTPUT/'initial_checkpoints'/'phase'/mode/'actor.npz'
        if weights.is_file():
            result['initial_actor_binding'] = compare_phase_initial_actor(run/'step_000000000/params.pkl', weights)
    if job['kind'] == 'evaluate' and read(run/'run.json')['parent_sha256'] != plan['parent_sha256']:
        raise ValueError(f'R01 replay weights differ at {run}')
    if mode == 'original' and job['family'] == 'geometry' and job['kind'] == 'train':
        result['historical_reproduction'] = inspect_geometry_reproduction(run, ARCHIVE/name, job)
    elif mode == 'original' and job['kind'] == 'evaluate':
        archived = inspect_test(ARCHIVE/name, options['conditions'])
        result['historical_reproduction'] = {
            'weight_bytes_match': plan['parent_sha256'] == digest(ARCHIVE/job['parent']),
            'heldout_cases_match': result['episodes'] == archived['episodes'],
        }
    save(run/'complete.json', dict(summary_sha256=digest(run/'summary.json'), protocol_sha256=digest(config)),
         freeze=True)
    return result


def geometry_push_adaptation(outcomes):
    comparisons = {}
    for family in ('geo_direct', 'geo_course'):
        base, push = f'{family}_heldout', f'{family}_push_heldout'
        if any(base not in jobs or push not in jobs for jobs in outcomes.values()):
            continue
        comparisons[family] = {}
        for metric in outcomes['original'][base]['episodes']:
            per_arm = {}
            changes = {}
            for mode in ('original', 'recovery'):
                before = outcomes[mode][base]['episodes'][metric]
                after = outcomes[mode][push]['episodes'][metric]
                comparison = paired_cases(dict(zip(SEEDS, after, strict=True)), dict(zip(SEEDS, before, strict=True)))
                per_arm[mode] = dict(before=sum(before), after=sum(after), **comparison)
                changes[mode] = dict(zip(SEEDS, (b-a for a, b in zip(before, after, strict=True)), strict=True))
            relative = paired_cases(changes['recovery'], changes['original'])
            comparisons[family][metric] = dict(**per_arm, recovery_gain_minus_original=relative)
    return comparisons


def report_geometry_curriculum(plan):
    """Compare matched geometry training with and without the reset curriculum."""
    comparisons = {}
    modes = ('original', 'recovery')
    for mode in modes:
        root = OUTPUT/mode
        names = ('geo_direct', 'geo_course')
        runs = [root/name for name in names]
        if not all((run/'complete.json').is_file() for run in runs):
            continue
        budgets = None
        scores = {}
        for name, run in zip(names, runs, strict=True):
            marker = read(run/'complete.json')
            if (marker['summary_sha256'] != digest(run/'summary.json')
                    or marker['protocol_sha256'] != digest(run.with_suffix('.json'))):
                raise ValueError(f'The registered R01 result changed at {run}')
            job = plan['jobs'][name]
            trace = inspect_curve(run, job)
            if budgets is not None and budgets != trace['x']:
                raise ValueError('R01 curriculum and direct curves use different budgets')
            budgets = trace['x']
            scores[name] = [cases(run/f'batch_{point:03d}', ('nominal', 'single'), DEV_SEEDS)
                            for point in job['checkpoints']]
        direct, course = (scores[name] for name in names)
        direct_recipe, course_recipe = (read(run/'training_protocol.json')['recipe'] for run in runs)
        if (direct_recipe['course'] or not course_recipe['course']
                or dict(direct_recipe, course=True) != course_recipe
                or digest(runs[0]/'batch_000/params.pkl') != digest(runs[1]/'batch_000/params.pkl')
                or direct[0] != course[0]):
            raise ValueError(f'Unmatched R01 base curriculum comparison for {mode}')
        curves = {}
        for metric in ('nominal_delivery', 'single_delivery', 'single_sustained'):
            counts = [[sum(row[metric]) for row in rows] for rows in (direct, course)]
            stats = [convergence(np.asarray(budgets), np.asarray(values)/len(DEV_SEEDS), .75) for values in counts]
            checkpoint_pairs = {budget: paired_cases(dict(zip(DEV_SEEDS, after[metric], strict=True)),
                                                       dict(zip(DEV_SEEDS, before[metric], strict=True)))
                                for budget, before, after in zip(budgets, direct, course, strict=True)}
            curves[metric] = dict(direct=dict(counts=counts[0], **stats[0]), course=dict(counts=counts[1], **stats[1]),
                                  course_minus_direct_auc=stats[1]['auc']-stats[0]['auc'], checkpoints=checkpoint_pairs)
        comparisons[mode] = dict(budgets=budgets, training_seed=direct_recipe['seed'], curves=curves)
    if not comparisons:
        raise ValueError('No complete pairs of registered direct and curriculum training')
    save(OUTPUT/'geometry_curriculum_development.json',
         dict(complete=len(comparisons) == len(modes), expected_modes=list(modes),
              development_seeds=DEV_SEEDS, threshold=.75, comparisons=comparisons))


def report_geometry_curriculum_holdouts(plan):
    """Measure the effect of adding a curriculum on the same independent cases."""
    modes = ('original', 'recovery')
    stages = {}
    for stage, continuation in (('base', ''), ('after_disturbance_training', '_push')):
        jobs = tuple(f'geo_{family}{continuation}_heldout' for family in ('direct', 'course'))
        evidence = {}
        for mode in modes:
            root = OUTPUT/mode
            directories = [root/name for name in jobs]
            if not all((directory/'complete.json').is_file() for directory in directories):
                continue
            fingerprints, flags = [], []
            for name, directory in zip(jobs, directories, strict=True):
                options = plan['jobs'][name]
                marker = read(directory/'complete.json')
                metadata = read(directory/'run.json')
                if (marker['summary_sha256'] != digest(directory/'summary.json')
                        or marker['protocol_sha256'] != digest(directory.with_suffix('.json'))
                        or metadata['parent_sha256'] != digest(root/options['parent'])
                        or metadata['test_seeds'] != SEEDS):
                    raise ValueError(f'The registered R01 holdout changed at {directory}')
                fingerprints.append(tuple(metadata[key] for key in ('plan_sha256', 'scorer_sha256', 'fit_sha256')))
                flags.append(inspect_test(directory, options['options']['conditions'])['episodes'])
            if fingerprints[0] != fingerprints[1] or flags[0].keys() != flags[1].keys():
                raise ValueError(f'R01 curriculum holdout does not match the direct holdout for {mode}')
            evidence[mode] = flags
        if not evidence:
            continue
        scores = {}
        for metric in next(iter(evidence.values()))[0]:
            scores[metric] = {}
            differences = {}
            for mode, (direct, course) in evidence.items():
                before, after = direct[metric], course[metric]
                differences[mode] = dict(zip(SEEDS, (b-a for a, b in zip(before, after, strict=True)), strict=True))
                scores[metric][mode] = dict(direct=sum(before), course=sum(after),
                                           **paired_cases(dict(zip(SEEDS, after, strict=True)),
                                                          dict(zip(SEEDS, before, strict=True))))
            if len(differences) == len(modes):
                scores[metric]['recovery_minus_original_curriculum_effect'] = paired_cases(
                    differences['recovery'], differences['original'])
        stages[stage] = dict(compared_modes=list(evidence), scores=scores)
    if stages:
        save(OUTPUT/'geometry_curriculum_holdouts.json',
             dict(complete=len(stages) == 2 and all(len(s['compared_modes']) == len(modes) for s in stages.values()),
                  case_ids=SEEDS, stages=stages))


def execute(plan, fit, minimum_memory, *, geometry_direct_only=False, geometry_direct_heldout=False,
            geometry_only=False, phase_only=False):
    geometry = geometry_direct_only or geometry_direct_heldout or geometry_only
    modes = ('recovery', 'original') if geometry else ('original', 'recovery')
    jobs = plan['jobs']
    output = OUTPUT/'progress.json'
    if phase_only:
        jobs = {name: job for name, job in jobs.items() if name.startswith('bc_')}
        output = OUTPUT/'phase_progress.json'
    elif geometry_direct_heldout:
        jobs = {name: jobs[name] for name in ('geo_direct', 'geo_direct_heldout')}
        output = OUTPUT/'geometry_direct_heldout_progress.json'
    elif geometry_direct_only:
        jobs = {'geo_direct': jobs['geo_direct']}
        output = OUTPUT/'geometry_direct_progress.json'
    elif geometry_only:
        names = ('geo_direct', 'geo_direct_heldout', 'geo_direct_push', 'geo_direct_push_heldout',
                 'geo_course', 'geo_course_heldout', 'geo_course_push', 'geo_course_push_heldout')
        jobs = {name: jobs[name] for name in names}
        output = OUTPUT/'geometry_progress.json'
    outcomes = {mode:{} for mode in modes}
    paired = {}
    incomplete = {}
    for name,job in jobs.items():
        for mode in modes:
            key = f'{mode}/{name}'
            if job['parent'] and Path(job['parent']).parts[0] not in outcomes[mode]:
                incomplete[key] = 'parent did not complete'
                continue
            print('START', mode, name, flush=True)
            try:
                outcomes[mode][name] = run_job(mode, name, job, fit, minimum_memory)
            except subprocess.CalledProcessError as error:
                incomplete[key] = f'child exited {error.returncode}'
                print('INCOMPLETE', key, incomplete[key], flush=True)
        if any(name not in outcomes[mode] for mode in modes):
            continue
        old, mapped = (outcomes[mode][name] for mode in ('original', 'recovery'))
        if job['kind'] == 'train':
            paired[name] = {metric:dict(auc_delta=right['auc']-left['auc'],
                                       above_start_auc_delta=(right['auc']-right['first'])-(left['auc']-left['first']),
                                       original_confirmation=left['confirmation_step'],
                                       recovery_confirmation=right['confirmation_step'])
                            for metric,left in old['outcomes'].items()
                            for right in [mapped['outcomes'][metric]]}
        else:
            paired[name] = {}
            for metric, baseline in old['episodes'].items():
                recovery = mapped['episodes'][metric]
                comparison = paired_cases(dict(zip(SEEDS, recovery, strict=True)),
                                          dict(zip(SEEDS, baseline, strict=True)))
                paired[name][metric] = dict(original=sum(baseline), recovery=sum(recovery), **comparison)
        save(output, dict(expected=len(jobs), verified=len(paired), results=outcomes,
                          paired=paired, push_adaptation=geometry_push_adaptation(outcomes), incomplete=incomplete))
        if name.startswith('bc_') and job['kind'] == 'evaluate':
            report_phase_learning_curves(plan)
        if name == 'geo_course' and 'geo_direct' in paired:
            report_geometry_curriculum(plan)
        if name in ('geo_course_heldout', 'geo_course_push_heldout'):
            report_geometry_curriculum_holdouts(plan)
    if incomplete:
        save(output, dict(expected=len(jobs), verified=len(paired), results=outcomes,
                          paired=paired, push_adaptation=geometry_push_adaptation(outcomes), incomplete=incomplete))
        raise RuntimeError(f'Incomplete R01 runs: {", ".join(incomplete)}')


def replay_geometry_learning_curve(plan, fit, minimum_memory, training):
    """Score frozen geometry checkpoints on one common nominal holdout."""
    job = plan['jobs'][training]
    heldout = f'{training}_heldout'
    curve = f'{training}_learning_curve'
    points = job['checkpoints']
    samples = job['options']['samples']
    modes = ('recovery', 'original')
    output = OUTPUT/f"geometry_{training.removeprefix('geo_')}_learning_curve.json"
    scorer_hash = digest(ROOT/'scripts/train_s17_soft_repair.py')
    fit_hash = digest(fit)
    for mode in modes:
        root = OUTPUT/mode
        for directory in (root/training, root/heldout):
            marker = read(directory/'complete.json')
            if (marker['summary_sha256'] != digest(directory/'summary.json')
                    or marker['protocol_sha256'] != digest(directory.with_suffix('.json'))):
                raise ValueError(f'The registered R01 result changed at {directory}')
        inspect_curve(root/training, job)

    checkpoints = {}
    for batch in points:
        budget = batch*samples
        checkpoints[budget] = {}
        case_scores = {}
        for mode in modes:
            root = OUTPUT/mode
            checkpoint = f'batch_{batch:03d}'
            parent = (root/training/checkpoint/'params.pkl').resolve()
            weight = digest(parent)
            if batch == points[-1]:
                run = root/heldout
                inspect_test(run, plan['jobs'][heldout]['options']['conditions'])
            else:
                run = root/curve/checkpoint
                direct_start = root/'geo_direct_learning_curve'/checkpoint
                if training == 'geo_course' and batch == 0 and (direct_start/'summary.json').is_file():
                    if weight == read(direct_start/'run.json')['parent_sha256']:
                        run = direct_start
                options = dict(parent=str(parent), output=str(run), conditions=['nominal'], workers=1)
                binding = dict(parent_sha256=weight, driver_sha256=scorer_hash, fit_sha256=fit_hash)
                with lock_output(run):
                    if not (run/'summary.json').is_file():
                        wait_for_memory(minimum_memory, 'S17 R01 repair')
                        replay_native_heldout(run, mode, options, binding, fit)
                    inspect_test(run, ('nominal',))
            record = read(run/'run.json')
            if (record['parent_sha256'] != weight or record['test_seeds'] != SEEDS
                    or record['scorer_sha256'] != scorer_hash or record['fit_sha256'] != fit_hash):
                raise ValueError(f'R01 holdout protocol changed at {run}')
            deliveries = cases(run, ('nominal',), SEEDS)['nominal_delivery']
            case_scores[mode] = dict(zip(SEEDS, deliveries, strict=True))
            checkpoints[budget][mode] = dict(deliveries=sum(deliveries), starts=len(SEEDS),
                                              weight_sha256=weight, run=str(run.relative_to(OUTPUT)))
        checkpoints[budget]['paired_delivery'] = paired_cases(case_scores['recovery'], case_scores['original'])
        save(output, dict(complete=False, expected_checkpoints=len(points), checkpoints=checkpoints))
        print('R01 nominal independent learning curve', training, budget, checkpoints[budget], flush=True)
    results = {mode: convergence(np.asarray(list(checkpoints)),
                np.asarray([checkpoint[mode]['deliveries'] for checkpoint in checkpoints.values()])/len(SEEDS), .75)
               for mode in modes}
    original, recovery = (results[mode] for mode in ('original', 'recovery'))
    area_delta = recovery['auc']-original['auc']
    comparison = dict(auc_delta=area_delta, above_start_auc_delta=area_delta-(recovery['first']-original['first']),
                      original_confirmation=original['confirmation_step'], recovery_confirmation=recovery['confirmation_step'])
    save(output, dict(complete=True, expected_checkpoints=len(points), checkpoints=checkpoints, convergence=results,
                      paired_convergence=comparison))
    if all((OUTPUT/f'geometry_{family}_learning_curve.json').is_file() for family in ('direct', 'course')):
        report_geometry_learning_curve_comparison(plan)


def report_geometry_learning_curve_comparison(plan):
    """Pair the independent direct and curriculum tests at each shared budget."""
    families = ('direct', 'course')
    modes = ('original', 'recovery')
    paths = [OUTPUT/f'geometry_{family}_learning_curve.json' for family in families]
    curves = [read(path) for path in paths]
    points = plan['jobs']['geo_direct']['checkpoints']
    budgets = [str(point*plan['jobs']['geo_direct']['options']['samples']) for point in points]
    if any(list(curve['checkpoints']) != budgets[:len(curve['checkpoints'])] for curve in curves):
        raise ValueError('R01 independent learning curves use different checkpoint grids')
    comparisons = {}
    scorer_hash = digest(ROOT/'scripts/train_s17_soft_repair.py')
    for budget, point in zip(budgets, points, strict=True):
        if not all(budget in curve['checkpoints'] for curve in curves):
            continue
        checkpoint = comparisons[budget] = {}
        changes = {}
        for mode in modes:
            values = []
            for family, curve in zip(families, curves, strict=True):
                row = curve['checkpoints'][budget][mode]
                directory = OUTPUT/row['run']
                record = read(directory/'run.json')
                root = OUTPUT/mode
                batch = f'batch_{point:03d}'
                weight = digest(root/f'geo_{family}'/batch/'params.pkl')
                expected = (root/f'geo_{family}_heldout' if point == points[-1] else
                            root/f'geo_{family}_learning_curve'/batch)
                allowed = {expected}
                if point == 0 and family == 'course':
                    allowed.add(root/'geo_direct_learning_curve'/batch)
                if (directory not in allowed or record['parent_sha256'] != weight or row['weight_sha256'] != weight
                        or record['test_seeds'] != SEEDS or record['fit_sha256'] != plan['fit_sha256']
                        or record['scorer_sha256'] != scorer_hash):
                    raise ValueError(f'Unmatched R01 independent result at {directory}')
                flags = cases(directory, ('nominal',), SEEDS)['nominal_delivery']
                if row['starts'] != len(SEEDS) or row['deliveries'] != sum(flags):
                    raise ValueError(f'R01 independent result differs from the individual scores at {directory}')
                values.append(dict(zip(SEEDS, flags, strict=True)))
            direct, course = values
            checkpoint[mode] = dict(direct=sum(direct.values()), course=sum(course.values()),
                                    **paired_cases(course, direct))
            changes[mode] = {seed:course[seed]-direct[seed] for seed in SEEDS}
        checkpoint['recovery_minus_original_curriculum_effect'] = paired_cases(changes['recovery'], changes['original'])
    complete = all(curve['complete'] for curve in curves) and len(comparisons) == len(budgets)
    result = dict(complete=complete, case_ids=SEEDS, checkpoints=comparisons)
    if complete:
        result['training_comparison'] = {mode:{
            'course_minus_direct_auc': curves[1]['convergence'][mode]['auc']-curves[0]['convergence'][mode]['auc'],
            'confirmation_rollouts': {family:curve['convergence'][mode]['confirmation_step']
                                      for family, curve in zip(families, curves, strict=True)},
        } for mode in modes}
    save(OUTPUT/'geometry_learning_curve_comparison.json', result)


def replay_initial_checkpoints(plan, fit, minimum_memory):
    """Verify the original R01 initial actors and score the paired R1 actors natively."""
    from s19_ball_r01_entry import closure_endpoints, geometry, mapped_sim, phase, remapped_clone
    from s17_ball import BallGrasp

    output = OUTPUT/'initial_checkpoints'
    output.mkdir(exist_ok=True)
    seeds = list(DEV_SEEDS)
    conditions = ('nominal', 'single')
    mapped = mapped_sim(fit)
    hand = phase.check_hand()
    if hand != read(ARCHIVE/'hand_model.json'):
        raise ValueError('Initial R01 replay uses a different Orca hand')
    save(output/'hand_model.json', hand, freeze=True)

    source_plan = phase.load_plan(phase.PLAN)
    chart = geometry.pad_chart(source_plan)
    phase_defaults = plan['jobs']['bc_base']['options']
    scale = np.full(17, np.log(np.expm1(phase_defaults['std']-.001)), np.float32)
    phase_path = ARCHIVE/'bc_base/step_000000000'
    geometry_paths = [ARCHIVE/name/'batch_000' for name in ('geo_direct', 'geo_course')]
    originals = {'phase': phase_path, 'geometry': geometry_paths[0]}
    actors = {}
    clone_error = {}
    for mode in ('original', 'recovery'):
        weights, clone_error[mode] = (phase.clone(TEACHER) if mode == 'original'
                                     else remapped_clone(TEACHER, mapped))
        actors['phase', mode] = dict(phase=weights, feedback=np.zeros((11, 17), np.float32), scale=scale)
        mean = np.zeros(geometry.DIM, np.float32)
        endpoint = geometry.endpoints if mode == 'original' else closure_endpoints(mapped)
        with patch.object(geometry, 'endpoints', endpoint):
            actors['geometry', mode] = dict(geometry.phase_policy(source_plan.ctrl_open, chart, mean), action_mean=mean)

    for family, paths in (('phase', [phase_path]), ('geometry', geometry_paths)):
        for path in paths:
            archived_actor = load_native_actor(path/'params.pkl')
            reconstructed = actors[family, 'original']
            if reconstructed.keys() != archived_actor.keys():
                raise ValueError(f'Unexpected original R01 actor structure at {path}')
            for key, value in reconstructed.items():
                np.testing.assert_array_equal(value, archived_actor[key], err_msg=f'{path}: {key}')
    binding = dict(online_steps=0, fit_sha256=digest(fit), teacher_sha256=plan['teacher_sha256'],
                   development_seeds=seeds, conditions=list(conditions), cloning_error=clone_error,
                   original_actor_sha256={family: [digest(path/'params.pkl') for path in paths]
                                          for family, paths in (('phase', [phase_path]), ('geometry', geometry_paths))})
    save(output/'protocol.json', binding, freeze=True)
    verified = {}
    flags = {}
    for (family, mode), actor in actors.items():
        directory = output/family/mode
        directory.mkdir(parents=True, exist_ok=True)
        weights = directory/'actor.npz'
        if not weights.is_file():
            temporary = weights.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, **actor)
            temporary.replace(weights)
        with np.load(weights, allow_pickle=False) as current:
            if set(current.files) != actor.keys():
                raise ValueError(f'Unexpected saved R01 actor at {weights}')
            for key, value in actor.items():
                np.testing.assert_array_equal(current[key], value)
        for condition in conditions:
            wait_for_memory(minimum_memory, 'R01 native initial checkpoints')
            sim = BallGrasp(source_plan, **phase.condition_args('soft', condition))
            path = directory/condition/'episodes.json'
            path.parent.mkdir(exist_ok=True)
            episodes = read(path) if path.is_file() else []
            if [row['seed'] for row in episodes] != seeds[:len(episodes)]:
                raise ValueError(f'Unexpected saved R01 initial cases at {path}')
            for seed in seeds[len(episodes):]:
                row, _ = phase.evaluate_one(sim, condition, seed, actor, False)
                episodes.append(loads(dumps(row, default=lambda value: value.tolist())))
                save(path, episodes)
            if mode == 'original':
                old = read(originals[family]/condition/'episodes.json')
                if [row['seed'] for row in old] != seeds or any(
                        before[key] != after[key] for before, after in zip(old, episodes, strict=True) for key in METRICS):
                    raise ValueError(f'Native replay disagrees with original R01 scores at {path}')
                if family == 'geometry':
                    course = read(geometry_paths[1]/condition/'episodes.json')
                    if any(before[key] != after[key] for before, after in zip(course, episodes, strict=True)
                           for key in (*METRICS, 'seed')):
                        raise ValueError(f'Archived course and direct zero-step scores differ at {path}')
            print(family, mode, condition, 'delivery', sum(row['delivery'] for row in episodes),
                  'sustained', sum(row['sustained'] for row in episodes), flush=True)
        scores = cases(directory, conditions, seeds)
        flags[family, mode] = scores
        verified[f'{family}/{mode}'] = dict(actor_sha256=digest(weights),
                                            scores={key: sum(values) for key, values in scores.items()})
    mapping_equivalence = {
        'max_absolute_phase_weight_difference': float(np.max(np.abs(
            actors['phase', 'recovery']['phase']-actors['geometry', 'recovery']['phase']))),
        'max_absolute_feedback_weight_difference': float(np.max(np.abs(
            actors['phase', 'recovery']['feedback']-actors['geometry', 'recovery']['feedback']))),
        'same_development_outcomes': flags['phase', 'recovery'] == flags['geometry', 'recovery'],
    }
    save(output/'complete.json', dict(protocol_sha256=digest(output/'protocol.json'), runs=verified,
                                     replayed_cases=len(verified)*len(conditions)*len(seeds),
                                     mapped_initial_policy_comparison=mapping_equivalence))


def replay_phase_initial_holdout(plan, minimum_memory):
    """Measure both frozen BC actors before any online update on the phase-study holdout."""
    from train_s17_soft_repair import PLAN, TEST_SEEDS, check_hand, load_plan

    initial = OUTPUT/'initial_checkpoints'
    marker = read(initial/'complete.json')
    provenance = read(initial/'protocol.json')
    if (marker['protocol_sha256'] != digest(initial/'protocol.json') or provenance['online_steps'] != 0
            or provenance['fit_sha256'] != plan['fit_sha256'] or provenance['teacher_sha256'] != plan['teacher_sha256']
            or list(TEST_SEEDS) != SEEDS or check_hand() != read(initial/'hand_model.json')
            or read(initial/'hand_model.json') != read(ARCHIVE/'hand_model.json')):
        raise ValueError('Frozen initial BC actors, hand, or test population changed')
    modes = ('original', 'recovery')
    conditions = [condition for name in ('bc_base_heldout', 'bc_base_effective_friction')
                  for condition in plan['jobs'][name]['options']['conditions']]
    output = OUTPUT/'bc_initial_heldout'
    actors, hashes = {}, {}
    for mode in modes:
        path = initial/'phase'/mode/'actor.npz'
        hashes[mode] = digest(path)
        if hashes[mode] != marker['runs'][f'phase/{mode}']['actor_sha256']:
            raise ValueError(f'Initial BC actor changed at {path}')
        with np.load(path, allow_pickle=False) as weights:
            actors[mode] = {key:weights[key] for key in weights.files}
    with lock_output(output):
        output.mkdir(parents=True, exist_ok=True)
        save(output/'protocol.json', dict(online_steps=0, test_seeds=SEEDS, conditions=conditions,
             actor_sha256=hashes, fit_sha256=plan['fit_sha256'], teacher_sha256=plan['teacher_sha256'],
             plan_sha256=digest(PLAN), scorer_sha256=digest(ROOT/'scripts/train_s17_soft_repair.py')), freeze=True)
        model = load_plan(PLAN)
        results = {}
        for condition in conditions:
            scores = {}
            for mode in modes:
                wait_for_memory(minimum_memory, 'R01 initial BC holdout')
                replay_native_cases(output/mode, model, actors[mode], condition)
                scores[mode] = cases(output/mode, (condition,), SEEDS)
                print('R01 independent initial BC', mode, condition,
                      sum(scores[mode][f'{condition}_delivery']), '/', len(SEEDS), flush=True)
            results[condition] = {}
            for key, baseline in scores['original'].items():
                recovery = scores['recovery'][key]
                comparison = paired_cases(dict(zip(SEEDS, recovery, strict=True)),
                                          dict(zip(SEEDS, baseline, strict=True)))
                results[condition][key] = dict(original=sum(baseline), recovery=sum(recovery), **comparison)
            save(output/'progress.json', dict(complete=len(results) == len(conditions), results=results,
                 protocol_sha256=digest(output/'protocol.json'), expected_conditions=conditions))
        report_original_phase_archive(plan)


def report_original_phase_archive(plan):
    """Pair the new original BC zero-step trials with the historical selected PPO policies."""
    input_root = OUTPUT/'bc_initial_heldout'
    protocol = read(input_root/'protocol.json')
    initial = OUTPUT/'initial_checkpoints/phase/original/actor.npz'
    archived_initial = ARCHIVE/'bc_base/step_000000000/params.pkl'
    if (protocol['actor_sha256']['original'] != digest(initial) or protocol['online_steps'] != 0
            or protocol['test_seeds'] != SEEDS or protocol['fit_sha256'] != plan['fit_sha256']
            or not compare_phase_initial_actor(archived_initial, initial)['matches_evaluated_actor']):
        raise ValueError('The independent original BC initial actor differs from the archived one')
    results = {}
    for condition in protocol['conditions']:
        source = input_root/'original'/condition/'episodes.json'
        if not source.is_file() or len(read(source)) != len(SEEDS):
            continue
        suffix = 'effective_friction' if condition == 'compound_effective' else 'heldout'
        jobs = [f'bc_{stage}_{suffix}' for stage in ('base', 'push')]
        stages = ['initial_without_ppo', 'archived_after_base_ppo', 'archived_after_disturbance_ppo']
        expected_parents = ('bc_base/step_000002560/params.pkl', 'bc_push/step_000002560/params.pkl')
        if tuple(plan['jobs'][name]['parent'] for name in jobs) != expected_parents:
            raise ValueError('The archived BC+PPO study selected different checkpoints')
        directories = [input_root/'original', *(ARCHIVE/name for name in jobs)]
        flags = [cases(directory, (condition,), SEEDS) for directory in directories]
        evidence = {name:digest(directory/condition/'episodes.json')
                    for name, directory in zip(stages, directories, strict=True)}
        outcomes = {}
        for key, initial_scores in flags[0].items():
            before, base, push = [dict(zip(SEEDS, scores[key], strict=True)) for scores in flags]
            outcomes[key] = dict(zip(stages, (sum(initial_scores), sum(base.values()), sum(push.values())), strict=True),
                                 original_bc_to_base_ppo=paired_cases(base, before),
                                 base_ppo_to_disturbance_ppo=paired_cases(push, base))
        results[condition] = dict(evidence_sha256=evidence, scores=outcomes)
    save(OUTPUT/'bc_initial_to_archive_comparison.json', dict(complete=len(results) == len(protocol['conditions']),
         archived_training_seed=plan['jobs']['bc_base']['options']['seed'], case_ids=SEEDS,
         selected_cumulative_control_steps=[0, 2560, 5120], conditions=results))


def report_phase_learning_curves(plan):
    """Measure selected BC and PPO checkpoints on the registered independent starts."""
    output = OUTPUT/'bc_phase_independent_learning_curves.json'
    with lock_output(output):
        report = phase_learning_curves(plan)
        if report is not None:
            save(output, report)


def verify_phase_training_start(mode, stage, job, actor):
    run = OUTPUT/mode/f'bc_{stage}'
    if not (run/'complete.json').is_file():
        return None
    marker = read(run/'complete.json')
    config = run.with_suffix('.json')
    if (marker['summary_sha256'] != digest(run/'summary.json')
            or marker['protocol_sha256'] != digest(config)):
        raise ValueError(f'R01 training commitment changed at {run}')
    checkpoint = run/'step_000000000/params.pkl'
    if stage == 'base':
        result = compare_phase_initial_actor(checkpoint, actor)
        if not result['matches_evaluated_actor']:
            raise ValueError(f'Independent R01 BC weight differs from training at {run}')
        return result

    parent = OUTPUT/mode/job['parent']
    parent_sha256 = digest(parent)
    if parent_sha256 != read(config)['parent_sha256'] or parent_sha256 != read(run/'run.json')['parent_sha256']:
        raise ValueError(f'R01 disturbance training used a different checkpoint at {run}')
    before, after = load_native_actor(parent), load_native_actor(checkpoint)
    if before.keys() != after.keys() or any(before[key].dtype != after[key].dtype or
                                            not np.array_equal(before[key], after[key]) for key in before):
        raise ValueError(f'R01 disturbance policy changed before training at {run}')
    return dict(parent_sha256=parent_sha256, checkpoint_sha256=digest(checkpoint), matches_parent_actor=True)


def delivery_regressions(before, after):
    """Count the outcome flags and physical limits of cases that lost delivery."""
    from s17_ball import MAX_FORCE, MAX_PENETRATION, MAX_STRAIN

    failed = [end for start, end in zip(before, after, strict=True)
              if start['delivery'] and not end['delivery']]
    return dict(cases=len(failed), never_lifted=sum(not row['lifted'] for row in failed),
                failed_hold=sum(not row['strict_hold'] for row in failed),
                failed_quality=sum(not row['full_quality'] for row in failed),
                exceeded_strain=sum(row['peak_strain'] > MAX_STRAIN for row in failed),
                exceeded_strain_before_release_only=sum(
                    row['peak_strain'] > MAX_STRAIN >= row['post_release_peak_strain'] for row in failed),
                exceeded_force=sum(row['peak_force_n'] > MAX_FORCE for row in failed),
                exceeded_penetration=sum(row['peak_penetration_m'] > MAX_PENETRATION for row in failed))


def compare_phase_friction(ordinary, effective):
    """Subtract ordinary three-push scores from lower-friction scores at each policy."""
    ordinary_evidence, ordinary_cases = ordinary
    effective_evidence, effective_cases = effective
    checkpoints = ordinary_cases['original'].keys() & effective_cases['original'].keys()
    comparisons = {}
    for budget in sorted(checkpoints):
        binding = 'actor_sha256' if budget == 0 else 'checkpoint_sha256'
        scores = {}
        schedules = set()
        for mode in ('original', 'recovery'):
            if ordinary_evidence[mode][budget][binding] != effective_evidence[mode][budget][binding]:
                raise ValueError(f'Friction comparisons require the same policy for {mode}/{budget}')
            before, after = ordinary_cases[mode][budget], effective_cases[mode][budget]
            for row in (*before, *after):
                schedules.add(tuple((e['start_sec'], e['duration_sec'], tuple(e['force_world_n']))
                                    for e in row['events']))
            scores[mode] = (before, after)
        if len(schedules) != 1 or len(next(iter(schedules))) != 3:
            raise ValueError(f'Friction comparisons require the same three planned pushes at {budget}')

        outcomes = {}
        for key in METRICS:
            changes, result = {}, {}
            for mode, (before, after) in scores.items():
                first, last = ({row['seed']: int(row[key]) for row in group} for group in (before, after))
                changes[mode] = {seed: last[seed]-first[seed] for seed in SEEDS}
                result[mode] = dict(compound=sum(first.values()), compound_effective=sum(last.values()),
                                    **paired_cases(last, first))
            result['recovery_minus_original_change'] = paired_cases(changes['recovery'], changes['original'])
            outcomes[key] = result
        comparisons[budget] = dict(planned_pushes=list(schedules)[0], outcomes=outcomes)
    return comparisons


def phase_learning_curves(plan):
    initial = OUTPUT/'bc_initial_heldout'
    if not (initial/'progress.json').is_file():
        return
    protocol = read(initial/'protocol.json')
    scorer = ROOT/'scripts/train_s17_soft_repair.py'
    bindings = dict(fit_sha256=plan['fit_sha256'], scorer_sha256=digest(scorer),
                    plan_sha256=digest(REFERENCE.parent/'inputs/grasp_plan.json'))
    if (read(initial/'progress.json')['protocol_sha256'] != digest(initial/'protocol.json')
            or any(protocol[key] != value for key, value in bindings.items())
            or protocol['online_steps'] != 0 or protocol['test_seeds'] != SEEDS
            or protocol['teacher_sha256'] != plan['teacher_sha256']):
        raise ValueError('Independent R01 BC scores use a different protocol')

    modes = ('original', 'recovery')
    jobs = plan['jobs']
    conditions = [condition for suffix in ('heldout', 'effective_friction')
                  for condition in jobs[f'bc_base_{suffix}']['options']['conditions']]
    if protocol['conditions'] != conditions:
        raise ValueError('R01 independent BC condition grid changed')
    actors = {mode: OUTPUT/'initial_checkpoints'/'phase'/mode/'actor.npz' for mode in modes}
    training_starts = {}
    for mode, actor in actors.items():
        if digest(actor) != protocol['actor_sha256'][mode]:
            raise ValueError(f'Independent R01 BC weight changed at {actor}')
        training_starts[mode] = {stage: verify_phase_training_start(mode, stage, jobs[f'bc_{stage}'], actor)
                                 for stage in ('base', 'push')}

    results, friction_inputs = {}, {}
    base_steps = jobs['bc_base']['options']['steps']
    push_steps = jobs['bc_push']['options']['steps']
    for condition in conditions:
        paths = {mode: [initial/mode] for mode in modes}
        budgets = [0]
        evidence = {mode: {0: dict(actor_sha256=protocol['actor_sha256'][mode])} for mode in modes}
        suffix = 'effective_friction' if condition == 'compound_effective' else 'heldout'
        for stage in ('base', 'push'):
            name = f'bc_{stage}_{suffix}'
            job = jobs[name]
            runs = {mode: OUTPUT/mode/name for mode in modes}
            if not all((run/'complete.json').is_file() for run in runs.values()):
                break
            parent = Path(job['parent'])
            local_budget = int(parent.parent.name.removeprefix('step_'))
            if (parent.parts[0] != f'bc_{stage}' or local_budget not in jobs[parent.parts[0]]['checkpoints']
                    or (stage == 'push' and jobs['bc_push']['parent'] != jobs[f'bc_base_{suffix}']['parent'])):
                raise ValueError(f'Unexpected R01 selection or continuation for {name}')
            budget = budgets[-1]+local_budget
            for mode, run in runs.items():
                marker = read(run/'complete.json')
                metadata = read(run/'run.json')
                weight_sha256 = digest(OUTPUT/mode/parent)
                if (training_starts[mode][stage] is None
                        or marker['summary_sha256'] != digest(run/'summary.json')
                        or marker['protocol_sha256'] != digest(run.with_suffix('.json'))
                        or metadata['parent_sha256'] != weight_sha256 or metadata['test_seeds'] != SEEDS
                        or metadata['conditions'] != job['options']['conditions']
                        or any(metadata[key] != value for key, value in bindings.items())):
                    raise ValueError(f'Independent R01 policy or condition changed at {run}')
                if stage == 'push':
                    if training_starts[mode][stage]['parent_sha256'] != evidence[mode][budgets[-1]]['checkpoint_sha256']:
                        raise ValueError(f'R01 disturbance training used a different parent at {run}')
                inspect_test(run, metadata['conditions'])
                evidence[mode][budget] = dict(checkpoint_sha256=weight_sha256)
                paths[mode].append(run)
            budgets.append(budget)

        scores, episodes = {}, {}
        for mode in modes:
            scores[mode], episodes[mode] = {}, {}
            for budget, path in zip(budgets, paths[mode], strict=True):
                raw = {}
                scores[mode][budget] = cases(path, (condition,), SEEDS, raw=raw)
                episodes[mode][budget] = raw[condition]
                evidence[mode][budget]['episodes_sha256'] = digest(path/condition/'episodes.json')
        outcomes = {}
        for metric in METRICS:
            key = f'{condition}_{metric}'
            paired_scores = {mode: {budget: dict(zip(SEEDS, scores[mode][budget][key], strict=True))
                                    for budget in budgets} for mode in modes}
            by_mode = {mode: [sum(rows.values()) for rows in paired_scores[mode].values()] for mode in modes}
            outcome = dict(success_counts=by_mode,
                           matched_checkpoints={budget: paired_cases(paired_scores['recovery'][budget],
                                                                      paired_scores['original'][budget])
                                                for budget in budgets})
            if len(budgets) > 1:
                outcome['per_arm_convergence'] = {mode: convergence(np.asarray(budgets),
                                                                     np.asarray(counts)/len(SEEDS), .75)
                                                  for mode, counts in by_mode.items()}
                outcome['intervals'] = {}
                for before, after in zip(budgets[:-1], budgets[1:], strict=True):
                    changes = {mode: {seed: int(paired_scores[mode][after][seed])-
                                            int(paired_scores[mode][before][seed]) for seed in SEEDS} for mode in modes}
                    interval = dict(
                        per_arm={mode: paired_cases(paired_scores[mode][after], paired_scores[mode][before])
                                 for mode in modes},
                        recovery_minus_original_gain=paired_cases(changes['recovery'], changes['original']))
                    if metric == 'delivery':
                        interval['delivery_regressions'] = {
                            mode: delivery_regressions(episodes[mode][before], episodes[mode][after]) for mode in modes}
                    outcome['intervals'][f'{before}-{after}'] = interval
            outcomes[metric] = outcome
        results[condition] = dict(selected_control_steps=budgets, evidence=evidence, outcomes=outcomes)
        if condition in ('compound', 'compound_effective'):
            friction_inputs[condition] = (evidence, episodes)
    return dict(complete=all(len(row['selected_control_steps']) == 3 for row in results.values()),
                training_seed=jobs['bc_base']['options']['seed'], case_ids=SEEDS,
                full_training_steps=dict(base=base_steps, disturbance=push_steps),
                training_actor_bindings=training_starts,
                effective_friction_sensitivity=compare_phase_friction(friction_inputs['compound'],
                                                                       friction_inputs['compound_effective']),
                threshold=.75, protocol_sha256=digest(initial/'protocol.json'), conditions=results)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, default=DEFAULT_FIT)
    parser.add_argument('--minimum-memory-kib', type=int, default=5_700_000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audit-only', action='store_true')
    mode.add_argument('--initial-only', action='store_true', help='Replay the original development checkpoints before PPO')
    mode.add_argument('--phase-initial-holdout', action='store_true',
                      help='Evaluate the two initial BC actors on the full independent phase-study test set')
    mode.add_argument('--report-phase-initial-archive', action='store_true',
                      help='Pair the initial original BC with the two selected historical PPO policies')
    mode.add_argument('--report-phase-learning-curves', action='store_true',
                      help='Compare the independent BC and selected PPO checkpoints at equal budgets')
    mode.add_argument('--geometry-direct-only', action='store_true', help='Train the full paired R01 direct geometry budget')
    mode.add_argument('--geometry-direct-heldout', action='store_true',
                      help='Verify the paired direct training and run its registered held-out scores')
    mode.add_argument('--geometry-only', action='store_true',
                      help='Run all four registered geometry training stages and their four held-out tests')
    mode.add_argument('--phase-only', action='store_true', help='Run the two BC+PPO training stages and their four tests')
    mode.add_argument('--geometry-direct-learning-curve', action='store_true',
                      help='Score every direct-training checkpoint on the registered normal holdout population')
    mode.add_argument('--geometry-course-learning-curve', action='store_true',
                      help='Score every curriculum checkpoint on the registered normal holdout population')
    mode.add_argument('--report-geometry-curriculum', action='store_true',
                      help='Compare completed geometry curricula on the registered development resets')
    mode.add_argument('--report-geometry-learning-curves', action='store_true',
                      help='Compare direct and curriculum learning on the same independent initial states')
    args = parser.parse_args()
    if args.minimum_memory_kib <= 0:
        parser.error('Available memory threshold must be positive')
    fit = args.fit.resolve()
    plan = audit(fit)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save(OUTPUT/'protocol.json', plan, freeze=True)
    print(f"Verified {len(plan['jobs'])} archived R01 recipes, two replay arms per recipe", flush=True)
    if args.initial_only:
        replay_initial_checkpoints(plan, fit, args.minimum_memory_kib)
    elif args.phase_initial_holdout:
        replay_phase_initial_holdout(plan, args.minimum_memory_kib)
    elif args.report_phase_initial_archive:
        report_original_phase_archive(plan)
    elif args.report_phase_learning_curves:
        report_phase_learning_curves(plan)
    elif args.geometry_direct_learning_curve or args.geometry_course_learning_curve:
        training = 'geo_course' if args.geometry_course_learning_curve else 'geo_direct'
        replay_geometry_learning_curve(plan, fit, args.minimum_memory_kib, training)
    elif args.report_geometry_curriculum:
        report_geometry_curriculum(plan)
        report_geometry_curriculum_holdouts(plan)
    elif args.report_geometry_learning_curves:
        report_geometry_learning_curve_comparison(plan)
    elif not args.audit_only:
        execute(plan, fit, args.minimum_memory_kib, geometry_direct_only=args.geometry_direct_only,
                geometry_direct_heldout=args.geometry_direct_heldout, geometry_only=args.geometry_only,
                phase_only=args.phase_only)


if __name__ == '__main__':
    main()
