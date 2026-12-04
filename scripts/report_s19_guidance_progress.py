"""Audit committed P01, C01, and L01 checkpoints while the GPU matrix runs."""

from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

from report_orca_suite import bootstrap_interval
from report_s19_cube import convergence, paired
from run_s19_guidance_history import (MODEL, PPO_SETTINGS, SOURCE, TRAINER, audit, digest,
                                     evaluate_steps, read, save)
import s19_guidance_scoring as scoring


def checkpoints(path, job, reference, backend, initial=None):
    archive = Path(job['archive'])
    config = read(path/'run_config.json')
    arm = 'residual' if job['arm'] == 'recovery' else job['arm']
    keys = ('reward', 'seed', 'init_std', 'learning_rate', 'steps', 'evals', 'eval_start', 'eval_count')
    if (any(config[key] != job[key] for key in keys)
            or any(config[key] != value for key, value in PPO_SETTINGS.items())
            or config['arm'] != arm or config['backend'] != backend
            or config['reference_sha256'] != reference or config['model_sha256'] != digest(MODEL)
            or read(path/'env_config.json') != read(archive/'env_config.json')):
        raise ValueError(f'Unexpected training configuration at {path}')
    seeds = list(range(job['eval_start'], job['eval_start']+job['eval_count']))
    scheduled = evaluate_steps(job)
    with (path/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows or [int(row['step']) for row in rows] != scheduled[:len(rows)]:
        raise ValueError(f'Checkpoint order differs from the archived plan: {path}')
    points = []
    for step, row in zip(scheduled, rows):
        checkpoint = path/f'step_{step:09d}'
        episodes = read(checkpoint/'episodes.json')
        flags = episodes['success30']
        if (episodes['seeds'] != seeds or len(flags) != len(seeds)
                or any(type(flag) is not bool for flag in flags)
                or float(row['success30']) != np.mean(flags)):
            raise ValueError(f'Committed success rates disagree with the episodes: {checkpoint}')
        if initial is not None:
            with np.load(checkpoint/'trajectories.npz', allow_pickle=False) as trace:
                states = trace['initial_qpos']
                np.testing.assert_array_equal(states, initial.setdefault('qpos', states))
                scoring.check_trace(trace, episodes)
        points.append(dict(step=step, success=sum(flags), cases=len(flags),
                           scores=dict(zip(seeds, map(int, flags), strict=True)),
                           weight_sha256=digest(checkpoint/'params.pkl')))
    return points


def rates(points):
    return np.asarray([point['success']/point['cases'] for point in points])


def comparison(job, control, comparator, new, baseline):
    count = min(len(new), len(baseline))
    left, right = new[:count], baseline[:count]
    steps = np.asarray([point['step'] for point in left])
    if steps.tolist() != [point['step'] for point in right]:
        raise ValueError(f'Guidance checkpoints differ for {job["name"]} and {control["name"]}')
    curve = {}
    if len(steps) > 1:
        a, b = rates(left), rates(right)
        curve = dict(recovery=convergence(steps, a, .75), control=convergence(steps, b, .75),
                     change_above_initial_auc=float(np.trapezoid((a-a[0])-(b-b[0]), steps)/steps[-1]))
    return dict(recovery=job['name'], control=control['name'], control_arm=control['arm'],
                control_init_std=control['init_std'], comparator=comparator,
                byte_equal_reset_verified=comparator == 'same_backend_rerun',
                trained_through=int(steps[-1]), curves=curve,
                points=[dict(step=x['step'], recovery=x['success'], control=y['success'],
                             paired=paired(x['scores'], y['scores']))
                        for x, y in zip(left, right, strict=True)])


def reward_effects(jobs, records, completed):
    groups = {}
    for job in jobs:
        if job['name'] in completed:
            key = (job['arm'], job['init_std'])
            groups.setdefault(key, {}).setdefault(job['seed'], {})[job['reward']] = records[job['name']]
    summaries = []
    for (arm, init_std), seeds in groups.items():
        matched = {seed: pair for seed, pair in seeds.items() if {'shaped', 'hold_only'} <= pair.keys()}
        if not matched:
            continue
        traces = {'shaped': [], 'hold_only': []}
        schedule = reset_ids = None
        for pair in matched.values():
            a, b = pair['shaped'], pair['hold_only']
            step_grid = [point['step'] for point in a]
            if schedule is None:
                schedule = step_grid
                reset_ids = list(a[0]['scores'])
            if (step_grid != schedule or [point['step'] for point in b] != schedule
                    or a[0]['weight_sha256'] != b[0]['weight_sha256']):
                raise ValueError(f'Reward comparison changes the initial policy or budget for {arm}')
            for reward, points in pair.items():
                if any(list(point['scores']) != reset_ids for point in points):
                    raise ValueError(f'Unpaired reward-comparison resets for {arm}')
                traces[reward].append([[point['scores'][s] for s in reset_ids] for point in points])
        steps = np.asarray(schedule)
        by_reward = {reward: np.asarray(values) for reward, values in traces.items()}
        differences = by_reward['shaped']-by_reward['hold_only']
        episode_auc = np.trapezoid(differences, steps, axis=1)/steps[-1]
        start = differences[:, 0, :]
        adjusted_auc = episode_auc-start
        intervals = None
        if len(matched)>1:
            intervals = dict(terminal=bootstrap_interval(differences[:, -1, :]),
                             auc=bootstrap_interval(episode_auc),
                             auc_above_initial=bootstrap_interval(adjusted_auc))
        aggregate = {reward: values.mean(axis=(0, 2)) for reward, values in by_reward.items()}
        summaries.append(dict(arm=arm, init_std=init_std, seeds=list(matched), steps=schedule,
                              counts={reward: values.sum(axis=(0, 2)).tolist() for reward, values in by_reward.items()},
                              cases_per_step=int(differences.shape[0]*differences.shape[2]),
                              curves={reward: convergence(steps, values, .75) for reward, values in aggregate.items()},
                              initial_outcome_disagreements_by_seed={seed: int(np.count_nonzero(change))
                                                                   for seed, change in zip(matched,start,strict=True)},
                              terminal_difference=float(differences[:, -1, :].mean()),
                              auc_difference=float(episode_auc.mean()),
                              auc_difference_above_initial=float(adjusted_auc.mean()), crossed_bootstrap_95=intervals))
    return summaries


def method_effects(groups):
    summaries = []
    for (reward, control, mapped_std, control_std), pairs in groups.items():
        seeds = sorted(pairs)
        sample = pairs[seeds[0]][0]
        steps = np.asarray([point['step'] for point in sample])
        reset_seeds = list(sample[0]['scores'])
        data = {'recovery': [], 'control': []}
        for seed in seeds:
            for arm, points in zip(data, pairs[seed], strict=True):
                if ([point['step'] for point in points] != steps.tolist()
                        or any(list(point['scores']) != reset_seeds for point in points)):
                    raise ValueError(f'No matched budget or test population for {reward}/{control}')
                data[arm].append([[point['scores'][reset] for reset in reset_seeds] for point in points])
        traces = {arm: np.asarray(rows, dtype=float) for arm, rows in data.items()}
        delta = traces['recovery']-traces['control']
        area = np.trapezoid(delta,steps,axis=1)/steps[-1]
        start = delta[:,0,:]
        endpoints = {'initial':start, 'terminal':delta[:,-1,:], 'auc':area, 'auc_above_initial':area-start}
        contrasts = {name:dict(net_difference=float(values.mean()), by_seed=values.mean(axis=-1).tolist(),
                              crossed_bootstrap_95=bootstrap_interval(values) if len(seeds)>1 else None)
                     for name, values in endpoints.items()}
        confirmations = {}
        for arm, values in traces.items():
            confirmed = []
            for trace in values:
                passing = trace.mean(axis=-1) >= .75
                onsets = np.flatnonzero(passing[:-1] & passing[1:])
                confirmed.append(int(steps[onsets[0]+1]) if len(onsets) else None)
            confirmations[arm] = dict(zip(seeds,confirmed,strict=True))
        summaries.append(dict(reward=reward, control_arm=control, mapped_init_std=mapped_std,
                              control_init_std=control_std, seeds=seeds, cases_per_seed=len(reset_seeds),
                              steps=steps.tolist(), counts_by_seed={arm: values.sum(axis=-1).astype(int).tolist()
                                                                 for arm, values in traces.items()},
                              confirmed_at=confirmations, effects=contrasts))
    return summaries


def heldout_panel(root, panel, jobs, experiment_sha, records):
    points = panel['points']
    seeds = panel['seeds']
    protocol = root/'protocol.json'
    results, initial = {}, {}
    if protocol.is_file():
        expected = dict(panel, paired_experiment_sha256=experiment_sha,
                        evaluator_sha256=digest(Path(scoring.__file__)))
        if read(protocol) != expected:
            raise ValueError(f'Independent guidance scoring uses a different protocol at {root}')
        for job in jobs:
            known = {row['step']: row['weight_sha256'] for row in records.get(job['name'], [])}
            for label, step in points.items():
                folder = root/f"{job['name']}_{label}"
                if not (folder/'result.json').is_file():
                    continue
                episode = read(folder/'result.json')
                if (episode['seeds'] != seeds or episode['ppo_steps'] != step
                        or episode['params_sha256'] != known.get(step)):
                    raise ValueError(f'Independent scores refer to the wrong checkpoint at {folder}')
                with np.load(folder/'traces.npz', allow_pickle=False) as trace:
                    qpos = trace['initial_qpos']
                    np.testing.assert_array_equal(qpos, initial.setdefault('qpos', qpos))
                    success = scoring.check_trace(trace, episode)
                results.setdefault(job['name'], {})[label] = success
    groups = {}
    for job in jobs:
        scores = results.get(job['name'], {})
        if scores.keys() != points.keys():
            continue
        bucket = groups.setdefault((job['reward'], job['arm'], job['init_std']), {})
        bucket[job['seed']] = np.stack([scores[label] for label in points]).astype(np.int8)
    summaries, comparisons = [], []
    for (reward, arm, std), entries in groups.items():
        train_seeds = sorted(entries)
        totals = np.stack([entries[seed] for seed in train_seeds]).sum(axis=(0, 2)).tolist()
        summaries.append(dict(reward=reward, arm=arm, init_std=std, training_seeds=train_seeds,
                              successes=dict(zip(points, totals, strict=True))))
        if arm != 'recovery':
            continue
        for (other_reward, control, control_std), baseline in groups.items():
            shared = sorted(entries.keys() & baseline.keys())
            if other_reward != reward or control == 'recovery' or not shared:
                continue
            difference = np.stack([entries[seed]-baseline[seed] for seed in shared])
            changes = difference-difference[:, :1]
            effects = {label: dict(difference=float(values.mean()), change_from_initial=float(net.mean()),
                                   difference_interval=bootstrap_interval(values) if len(shared)>1 else None,
                                   change_interval=bootstrap_interval(net) if len(shared)>1 else None)
                       for label, values, net in zip(points, difference.transpose(1, 0, 2),
                                                     changes.transpose(1, 0, 2), strict=True)}
            comparisons.append(dict(reward=reward, mapped_init_std=std, control=control,
                                    control_init_std=control_std, training_seeds=shared, effects=effects))
    return dict(steps=points, cases_per_checkpoint=len(seeds), expected=len(jobs)*len(points),
                verified=sum(map(len, results.values())), groups=summaries, comparisons=comparisons)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    experiment_path = args.root/'experiment.json'
    experiment = read(experiment_path)
    if experiment['trainer_sha256'] != digest(TRAINER):
        raise ValueError('The running guidance experiment uses another trainer')
    output = {}
    for name, suite in experiment['suites'].items():
        if suite != audit(name):
            raise ValueError(f'Frozen training matrix changed: {name}')
        initial, records, completed = {}, {}, set()
        for job in suite['jobs']:
            directory = args.root/name/job['name']
            if not (directory/'metrics.csv').is_file():
                continue
            summary_path = directory/'summary.json'
            summary = read(summary_path) if summary_path.is_file() else None
            reference = experiment['reference_sha256'] if job['arm'] == 'recovery' else digest(SOURCE)
            records[job['name']] = checkpoints(directory, job, reference, experiment['backend'], initial)
            if summary is not None:
                points = records[job['name']]
                if len(points) != job['evals'] or summary['last'] != rates(points)[-1]:
                    raise ValueError(f'Completed guidance job is missing checkpoint evidence: {directory}')
                completed.add(job['name'])
        pairs, archived, groups = [], {}, {}
        for job in suite['jobs']:
            new = records.get(job['name'])
            if job['arm'] != 'recovery' or not new:
                continue
            controls = [c for c in suite['jobs'] if c['arm'] != 'recovery' and
                        (c['reward'], c['seed']) == (job['reward'], job['seed']) and
                        (name != 'P01' or c['init_std'] == job['init_std'])]
            for control in controls:
                identity = control['name']
                if identity not in archived:
                    source = Path(control['archive'])
                    backend = read(source/'run_config.json')['backend']
                    archived[identity] = checkpoints(source, control, digest(SOURCE), backend)
                pairs.append(comparison(job, control, 'archived', new, archived[identity]))
                if identity in records:
                    pairs.append(comparison(job, control, 'same_backend_rerun', new, records[identity]))
                    if job['name'] in completed and identity in completed:
                        group = (job['reward'],control['arm'],job['init_std'],control['init_std'])
                        groups.setdefault(group, {})[job['seed']] = (new,records[identity])
        heldout = {panel: heldout_panel(args.root/name/panel, settings, suite['jobs'], digest(experiment_path), records)
                   for panel, settings in suite['test_panels'].items()}
        output[name] = dict(expected_arms=len(suite['jobs']), completed_arms=len(completed), heldout=heldout,
                            observed_arms={key: len(points) for key, points in records.items()}, pairs=pairs,
                            reward_effects=reward_effects(suite['jobs'],records,completed),
                            same_backend_method_effects=method_effects(groups))
    save(args.root/'verified_progress.json', output)
    print({name: (v['completed_arms'], v['expected_arms'], v['observed_arms']) for name, v in output.items()})


if __name__ == '__main__':
    main()
