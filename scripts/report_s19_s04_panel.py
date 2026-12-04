"""Audit S04 convergence on the frozen independent resets across all training seeds."""

from argparse import ArgumentParser
from collections import Counter
from csv import DictReader
import json
from math import ceil
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import numpy as np

from report_orca_suite import bootstrap_interval, sign_flip_pvalue
from report_s19_cube import S04_STEPS, convergence, episode_outcomes
from report_s19_mapping_ablation import selection
from report_s19_s02 import audited_curve, case_scores, completed_points, initial_states, label_cost
from run_s19_early_cube import ARMS, CUBE, REFERENCE, ROOT, S03, S04, digest, frozen, read


STEPS = (*S04_STEPS, 655_360)
NOMINAL = 'B0_nominal'
THRESHOLD = .75
SENSITIVITY_THRESHOLDS = (.70, THRESHOLD, .80, .90)
CONTACT_TOLERANCES_MM = (2, 3, 4, 5)


def panel(directory, run, steps, cases, resets, gain=1.):
    if not (directory/'metrics.csv').is_file():
        return {}
    protocol = read(directory/'protocol.json')
    config = read(run/'run_config.json')
    if (Path(protocol['run']).resolve() != run.resolve()
            or protocol['reference_sha256'] != digest(Path(config['reference']))
            or config['model_sha256'] != resets['archived_model_sha256']
            or digest(Path(config['model'])) != config['model_sha256']):
        raise ValueError(f'S04 checkpoint, reference or model binding changed: {directory}')
    scores = completed_points(directory, list(steps), [NOMINAL], cases, residual_gain=gain)
    if (directory/'complete.json').is_file():
        resets['committed_directories'] += 1
    if protocol.get('save_initial_states'):
        for condition, step in scores:
            path = directory/f'{condition}_step_{step:09d}_initial.npz'
            qpos = initial_states(path, cases)
            np.testing.assert_array_equal(qpos, resets.setdefault('qpos', qpos))
            np.testing.assert_allclose(qpos, resets['archived_qpos'], atol=2e-7, rtol=0.)
            delta = float(np.max(np.abs(qpos - resets['archived_qpos'])))
            resets['archived_max_abs_delta'] = max(resets.get('archived_max_abs_delta', 0.), delta)
            resets['verified_checkpoints'] += 1
    elif scores:
        resets['without_qpos'][str(directory.relative_to(ROOT))] = [step for _, step in scores]
    evaluated = {}
    for (condition, step), result in scores.items():
        rows = read(directory/f'{condition}_step_{step:09d}.json')
        outcomes = episode_outcomes(rows)
        tolerance_counts = {}
        if step == STEPS[-1]:
            eligible = np.isin(outcomes, ('success', 'penetration_over_3mm'))
            depth = np.array([row['post_release_penetration_m'] for row in rows])
            tolerance_counts = {mm: int(np.count_nonzero(eligible & (depth <= mm/1000)))
                                for mm in CONTACT_TOLERANCES_MM}
            if tolerance_counts[3] != int(result.sum()):
                raise ValueError(f'S04 primary contact tolerance does not reproduce the score: {directory}')
        evaluated[step] = result, outcomes, tolerance_counts
    return evaluated


def archival(spec):
    results = {}
    cases = spec['fresh_test_seeds']
    anchor = None
    model_sha256 = None
    for job in spec['jobs']:
        directory = ROOT/job['output']
        config = read(directory/'run_config.json')
        summary = read(directory/'summary.json')
        if (summary['status'] != 'completed' or summary['job_sha256'] != config['job_sha256']
                or any(config[key] != job[key] for key in ('group', 'seed', 'budget', 'eval_start', 'eval_count'))):
            raise ValueError(f'Archived S04 result differs from its job: {directory}')
        if job.get('checkpoint') and digest(ROOT/job['checkpoint']) != config['checkpoint_sha256']:
            raise ValueError(f'Archived S04 weight changed: {directory}')
        if model_sha256 is None:
            model_sha256 = config['model_sha256']
        if config['model_sha256'] != model_sha256 or digest(Path(config['model'])) != model_sha256:
            raise ValueError(f'Archived S04 model changed: {directory}')
        values = case_scores(directory/'evaluation/episodes.json', cases)
        if not np.isclose(values.mean(), summary['summaries']['evaluation']['clean_success30']):
            raise ValueError(f'Archived S04 case count differs from its summary: {directory}')
        qpos = initial_states(directory/'evaluation/initial_states.npz', cases)
        if anchor is None:
            anchor = qpos
        np.testing.assert_allclose(qpos, anchor, atol=2e-7, rtol=0.)
        results.setdefault(job['group'], {})[job['seed']] = int(values.sum())
    return results, anchor, model_sha256


def recorded_training_clock(run, steps, config):
    with (run/'metrics.csv').open() as stream:
        rows = list(DictReader(stream))
    if [int(row['step']) for row in rows] != steps:
        raise ValueError(f'S04 clock has a different checkpoint grid at {run}')
    elapsed = np.array([float(row['elapsed_sec']) for row in rows])
    evaluation = np.array([float(row['evaluation_sec']) for row in rows])
    total = read(run/'summary.json')['elapsed_sec']
    if (not np.isfinite(total) or not np.isfinite(elapsed).all() or not np.isfinite(evaluation).all()
            or np.any(evaluation <= 0) or np.any(np.diff(elapsed, prepend=0.) < evaluation)
            or elapsed[-1] > total):
        raise ValueError(f'Inconsistent S04 process clock at {run}')
    return dict(checkpoint_elapsed_sec=dict(zip(steps, elapsed.tolist(), strict=True)),
                total_elapsed_sec=total, development_evaluation_sec=float(evaluation.sum()),
                bc_sec=config.get('bc_sec'))


def development_curves(training, seeds):
    starts = {(job['eval_start'], job['eval_count']) for job in training.values()}
    if len(starts) != 1:
        raise ValueError('S04 training arms do not share a single development reset panel')
    start, count = starts.pop()
    steps = list(range(0, STEPS[-1]+1, 40960))
    protocol = dict(training_steps=steps[-1], dev_seeds=list(range(start, start+count)))
    curves, anchor = {}, None
    mapped_sha = digest(REFERENCE)
    for seed in seeds:
        curves[seed] = {}
        for arm, group in ARMS.items():
            run = CUBE/f's{seed}'/arm
            if not (run/'summary.json').is_file():
                continue
            archived = read(ROOT/training[group, seed]['output']/'run_config.json')
            config = read(run/'run_config.json')
            keys = ('steps', 'std', 'learning_rate', 'shaping', 'eval_start', 'eval_count', 'model_sha256')
            method = 'pure' if archived['method'] == 'ppo' else archived['method']
            reference_sha = mapped_sha if arm == 'recovery_R1' else archived['reference_sha256']
            if (config['method'] != method or any(config[key] != archived[key] for key in keys)
                    or config['checkpoint_interval'] != 40960
                    or config['model_sha256'] != digest(Path(config['model']))
                    or config['reference_sha256'] != reference_sha or digest(Path(config['reference'])) != reference_sha):
                raise ValueError(f'S04 development recipe or input changed: {run}')
            if arm == 'guided':
                observed = config['dataset_sha256']
                if observed != archived['dataset_sha256'] or (
                        config.get('dataset') and digest(Path(config['dataset'])) != observed):
                    raise ValueError(f'S04 development dataset changed: {run}')
            curve = audited_curve(run, protocol, seed)
            outcomes_by_checkpoint = {}
            for step in steps:
                point = run/f'step_{step:09d}'
                qpos = initial_states(point/'initial_states.npz', protocol['dev_seeds'])
                if anchor is None:
                    anchor = qpos
                np.testing.assert_array_equal(anchor, qpos)
                outcomes = episode_outcomes(read(point/'episodes.json'))
                outcomes_by_checkpoint[step] = dict(Counter(outcomes))
            curves[seed][arm] = dict(curve, episode_outcomes=outcomes_by_checkpoint,
                                     training_clock=recorded_training_clock(run, steps, config))
    verified = sum(len(arms) for arms in curves.values())
    return dict(protocol=protocol, steps=steps, verified_training_arms=verified,
                expected_training_arms=len(ARMS)*len(seeds),
                exact_development_qpos_checkpoints=verified*len(steps), curves=curves)


def write_report(path, result):
    with NamedTemporaryFile(mode='w', dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    Path(stream.name).replace(path)


def mapping_selection_equivalence():
    folder = REFERENCE.parent
    fit = read(folder/'fit.json')
    policies = {name: selection(folder, name, fit['methods'][name], fit)
                for name in ('fixed', 'nominal', 'recovery')}
    return dict(policies=policies,
                identical_reference_to_recovery=[name for name in ('fixed', 'nominal')
                    if policies[name]['reference_sha256'] == policies['recovery']['reference_sha256']])


def guided_preparation(training, seeds):
    frozen_inputs = read(S03/'development_protocol.json')['source_hashes']
    dataset, = (ROOT/name for name in frozen_inputs if name.endswith('trajectories.npz'))
    manifest = read(dataset.with_name('dataset_manifest.json'))
    config = read(dataset.with_name('run_config.json'))
    summary = read(dataset.with_name('summary.json'))
    attempts = read(dataset.parent/'step_000000000/episodes.json')
    expected = frozen_inputs[str(dataset.relative_to(ROOT))]
    evaluator = dataset.parent/'sources/train_orca_matched.py'
    if (digest(dataset) != expected or manifest['dataset_sha256'] != expected
            or config['mode'] != 'collect' or config['eval_count'] != manifest['attempts']
            or [row['seed'] for row in attempts] != list(range(config['eval_start'], config['eval_start']+config['eval_count']))
            or summary['status'] != 'completed' or summary['final_step'] != 0 or summary['rows'] != 1
            or any(manifest[k] != config[k] for k in ('model_sha256', 'reference_sha256'))
            or digest(evaluator) != config['source_sha256'][evaluator.name]
            or 'None, length=800)[1]' not in evaluator.read_text()):
        raise ValueError('The S04 BC demonstration collection differs from its archive')
    with np.load(dataset, allow_pickle=False) as packet:
        active = packet['active']
    if active.shape != (manifest['accepted'], 800) or len(manifest['seeds']) != len(active):
        raise ValueError('S04 BC demonstrations have a different count or horizon')
    split = len(active)*3//4
    measured = {}
    for seed in seeds:
        archived = ROOT/training[ARMS['guided'], seed]['output']
        current = CUBE/f's{seed}/guided'
        if not (current/'summary.json').is_file():
            continue
        original, config_now = (read(path/'run_config.json') for path in (archived, current))
        updates = config_now['bc_updates']
        if (config_now['dataset_sha256'] != expected or original['dataset_sha256'] != expected
                or any(read(path/'bc_loss.json')[-1]['step'] != updates for path in (archived, current))):
            raise ValueError(f'S04 BC source or supervised budget changed at seed {seed}')
        measured[seed] = dict(supervised_updates=updates, seconds=config_now['bc_sec'])
    return dict(dataset=str(dataset.relative_to(ROOT)), dataset_sha256=expected, shared_across_training_seeds=True,
                attempted_rollouts=manifest['attempts'], accepted_rollouts=len(active), control_steps_per_rollout=800,
                collection_control_steps=manifest['attempts']*800, archived_collection_seconds=summary['elapsed_sec'],
                active_label_steps=dict(training=int(active[:split].sum()), validation=int(active[split:].sum())),
                bc_training_by_seed=measured)


def restricted_confirmation(thresholds, budget, *, registered_seeds=None):
    """Compare all complete early curves, including those with no confirmation by budget."""
    if not thresholds:
        return None
    reached = dict(both=0, recovery_only=0, comparator_only=0, neither=0)
    totals = dict(recovery=0, comparator=0)
    differences = []
    for row in thresholds.values():
        a, b = row['recovery'], row['comparator']
        group = 'both' if a is not None and b is not None else (
            'recovery_only' if a is not None else 'comparator_only' if b is not None else 'neither')
        reached[group] += 1
        a_restricted, b_restricted = (budget if step is None else step for step in (a, b))
        totals['recovery'] += a_restricted
        totals['comparator'] += b_restricted
        differences.append(a_restricted - b_restricted)
    count = len(thresholds)
    result = dict(horizon=budget, training_seed_count=count, confirmed_by_horizon=reached,
                  mean_steps={arm: steps/count for arm, steps in totals.items()},
                  mean_difference_steps=mean(differences))
    if registered_seeds is not None and count > 1:
        # The common independent test panel stays fixed across bootstrap draws.
        result.update(paired_seed_bootstrap_95_steps=bootstrap_interval(np.asarray(differences)[:, None]),
                      paired_seed_sign_flip_p=(sign_flip_pvalue(differences)
                                               if list(thresholds) == registered_seeds else None))
    return result


def confirmation_sensitivity(rates, comparator, seeds, budget):
    steps = np.array(S04_STEPS)
    comparisons = {}
    for threshold in SENSITIVITY_THRESHOLDS:
        times = {}
        for seed in seeds:
            recovery, control = [
                convergence(steps, rates[arm, seed], threshold)['confirmation_step']
                for arm in ('recovery_R1', comparator)
            ]
            times[seed] = dict(recovery=recovery, comparator=control)
        comparisons[threshold] = dict(
            by_seed=times, restricted=restricted_confirmation(times, budget))
    return dict(training_seeds=seeds, comparison=comparisons)


def scoring_stage_convergence(outcomes, comparator, seeds, budget):
    """Pair the same early rollouts under each successive scoring requirement."""
    steps = np.array(S04_STEPS)
    mapped = 'recovery_R1'
    arms = (mapped, comparator)
    matched = [seed for seed in seeds if all(set(steps) <= outcomes[arm, seed].keys() for arm in arms)]
    if not matched:
        return None
    labels = {arm: np.array([[outcomes[arm, seed][step] for step in steps] for seed in matched])
              for arm in arms}
    stages = {'hold_30s': lambda rows: rows != 'hold_under_30s',
              'hold_30s_and_valid_final': lambda rows: ~np.isin(rows, ('hold_under_30s', 'invalid_final_frame')),
              'strict': lambda rows: rows == 'success'}

    def estimate(values):
        return dict(difference=float(values.mean()),
                    crossed_bootstrap_95=bootstrap_interval(values) if len(matched) > 1 else None)

    by_stage, contributions = {}, {}
    previous_increase = np.zeros((len(matched), labels[mapped].shape[-1]))
    for stage, criteria in stages.items():
        passes = {arm: criteria(rows) for arm, rows in labels.items()}
        rates = {arm: scores.mean(axis=2) for arm, scores in passes.items()}
        confirmation = {}
        for index, seed in enumerate(matched):
            confirmation[seed] = {
                label: convergence(steps, rates[arm][index], THRESHOLD)['confirmation_step']
                for label, arm in (('recovery', mapped), ('comparator', comparator))}
        delta = passes[mapped].astype(float) - passes[comparator]
        auc = np.trapezoid(delta, steps, axis=1)/budget
        increase = auc-delta[:, 0, :]
        by_stage[stage] = dict(successes={arm: scores.sum(axis=(0, 2)).tolist() for arm, scores in passes.items()},
                               confirmation_by_seed=confirmation,
                               restricted_confirmation=restricted_confirmation(confirmation, budget,
                                                                                registered_seeds=seeds),
                               auc=estimate(auc), auc_above_initial=estimate(increase))
        contributions[stage] = estimate(increase-previous_increase)
        previous_increase = increase
    return dict(training_seeds=matched, cases_per_seed=labels[mapped].shape[-1], online_steps=steps.tolist(),
                threshold=THRESHOLD, stages=by_stage, incremental_auc_above_initial=contributions)


def restricted_data_cost(thresholds, budget, data_steps, confirmation):
    """Charge each method for its shared data and online steps up to the common budget."""
    if not thresholds:
        return None
    online = {arm: sum(budget if row[arm] is None else row[arm] for row in thresholds.values())
              for arm in data_steps}
    total = {arm: online[arm] + steps for arm, steps in data_steps.items()}
    extra_data = data_steps['recovery'] - data_steps['comparator']
    savings = (online['comparator'] - online['recovery'])/len(thresholds)
    interval = confirmation.get('paired_seed_bootstrap_95_steps')
    saving_interval = [-bound for bound in reversed(interval)] if interval else None
    # Reusing one mapping is an extrapolation. Count the first reuse total that at least offsets its cost.
    break_even = ceil(extra_data/savings) if savings > 0 and extra_data > 0 else None
    reuse_range = ([ceil(extra_data/bound) for bound in reversed(saving_interval)]
                   if break_even is not None and saving_interval and saving_interval[0] > 0 else None)
    return dict(training_seeds=list(thresholds), horizon=budget, online_control_steps=online,
                shared_data_collection_control_steps=data_steps, total_control_steps=total,
                net_control_steps_saved=total['comparator']-total['recovery'],
                one_shared_mapping_reuse_projection=dict(
                    observed_mean_online_control_steps_saved_per_training_run=savings,
                    paired_seed_bootstrap_95_online_control_steps_saved=saving_interval,
                    incremental_shared_data_control_steps=extra_data,
                    total_runs_to_offset_shared_cost_at_observed_mean=break_even,
                    total_run_range_from_positive_saving_interval=reuse_range))


def endpoint_contact_sensitivity(by_arm, comparator, seeds):
    arms = ('recovery_R1', comparator)
    matched = [seed for seed in seeds if all(by_arm[arm][seed]['endpoint_contact_tolerances']
                                            for arm in arms)]
    if not matched:
        return None
    return dict(training_seeds=matched, step=STEPS[-1],
                successes={arm: {mm: sum(by_arm[arm][seed]['endpoint_contact_tolerances'][mm] for seed in matched)
                                 for mm in CONTACT_TOLERANCES_MM}
                           for arm in arms})


def hold_and_contact_summary(by_arm, seeds):
    """Distinguish sustained terminal holds from the registered contact-quality pass."""
    result = {}
    for arm, by_seed in by_arm.items():
        checkpoints = {}
        for step in STEPS:
            observed, counts = [], Counter()
            for seed in seeds:
                outcomes = by_seed[seed]['episode_outcomes'].get(step)
                if outcomes is not None:
                    observed.append(seed)
                    counts.update(outcomes)
            if observed:
                cases = sum(counts.values())
                valid_hold = cases-counts['hold_under_30s']-counts['invalid_final_frame']
                checkpoints[step] = dict(training_seeds=observed, cases=cases,
                    passed_hold_and_final=valid_hold, strict_successes=counts['success'],
                    contact_quality_failures=valid_hold-counts['success'], outcomes=dict(counts))
        result[arm] = checkpoints
    return result


def long_budget_transitions(scores_by_step, outcomes_by_step, verified_steps, seeds, budget):
    """Pair early and late budgets on exact starts and retain the terminal failure causes."""
    endpoint = STEPS[-1]
    categories = ('both_pass', 'gained', 'lost', 'neither_pass')
    result = {}
    for arm in ARMS:
        rows = {}
        unavailable_qpos = []
        terminal_causes = Counter()
        for seed in seeds:
            key = arm, seed
            scores = scores_by_step[key]
            if not {budget, endpoint} <= scores.keys():
                continue
            if not {budget, endpoint} <= verified_steps[key]:
                unavailable_qpos.append(seed)
                continue
            before, after = (scores[step].astype(bool) for step in (budget, endpoint))
            lost = before & ~after
            causes = Counter(outcomes_by_step[key][endpoint][lost])
            terminal_causes.update(causes)
            rows[seed] = dict(cases=len(before), both_pass=int(np.count_nonzero(before & after)),
                              gained=int(np.count_nonzero(~before & after)), lost=int(lost.sum()),
                              neither_pass=int(np.count_nonzero(~before & ~after)),
                              lost_by_endpoint_outcome=dict(causes))
        result[arm] = dict(by_seed=rows, completed_seeds_without_exact_qpos=unavailable_qpos,
                           lost_by_endpoint_outcome=dict(terminal_causes))
    shared = [seed for seed in seeds if all(seed in result[arm]['by_seed'] for arm in ARMS)]
    for arm in ARMS:
        rows = [result[arm]['by_seed'][seed] for seed in shared]
        result[arm]['totals_on_shared_seeds'] = {name: sum(row[name] for row in rows) for name in categories}
    return dict(from_steps=budget, to_steps=endpoint, shared_training_seeds=shared, methods=result)


def compare_training_clocks(development, comparator, thresholds, budget):
    fixed_budget, jointly_confirmed = {}, {}
    for seed, row in thresholds.items():
        clocks = development[seed]
        if not {'recovery_R1', comparator} <= clocks.keys():
            continue
        a, b = (clocks[arm]['training_clock']['checkpoint_elapsed_sec'] for arm in ('recovery_R1', comparator))
        fixed_budget[seed] = dict(recovery=a[budget], comparator=b[budget])
        if row['difference'] is not None:
            jointly_confirmed[seed] = dict(recovery=a[row['recovery']], comparator=b[row['comparator']])
    result = {}
    for name, pairs in (('fixed_online_budget', fixed_budget), ('jointly_confirmed', jointly_confirmed)):
        if pairs:
            result[name] = dict(
                by_seed_seconds=pairs,
                mean_seconds={arm: mean(pair[arm] for pair in pairs.values()) for arm in ('recovery', 'comparator')},
                total_seconds_saved=sum(pair['comparator']-pair['recovery'] for pair in pairs.values()))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--development-only', action='store_true')
    args = parser.parse_args()
    training, _, spec = frozen()
    seeds, cases, budget = (spec[key] for key in ('training_seeds', 'fresh_test_seeds', 'budget'))
    development = development_curves(training, seeds)
    if args.development_only:
        result = development
        write_report(args.output or CUBE/'s04_development_curves.json', result)
        print(f'S04 verified development curves: {result["verified_training_arms"]}/{result["expected_training_arms"]}',
              flush=True)
        return
    historical, archived_qpos, model_sha256 = archival(spec)
    by_arm = {arm: {} for arm in ARMS}
    scores_by_step = {}
    early_rates = {}
    outcomes_by_step = {}
    verified_steps = {}
    resets = dict(verified_checkpoints=0, committed_directories=0, archived_qpos=archived_qpos,
                  archived_model_sha256=model_sha256, without_qpos={})
    for seed in seeds:
        root = CUBE/f's{seed}'
        for arm in ARMS:
            short, long = (root/f'heldout_{arm}_S04{suffix}' for suffix in ('', '_long'))
            values = panel(short, root/arm, (0, budget), cases, resets)
            values.update(panel(long, root/arm, (40_960, 81_920, 122_880, 655_360), cases, resets))
            unverified = {step for directory in (short, long)
                          for step in resets['without_qpos'].get(str(directory.relative_to(ROOT)), [])}
            verified_steps[arm, seed] = values.keys() - unverified
            successes = {step: evaluated[0] for step, evaluated in values.items()}
            outcomes = {step: evaluated[1] for step, evaluated in values.items()}
            counts = {step: int(scores.sum()) for step, scores in successes.items()}
            stats = None
            if set(S04_STEPS) <= values.keys():
                rates = np.array([successes[step].mean() for step in S04_STEPS])
                early_rates[arm, seed] = rates
                stats = convergence(np.array(S04_STEPS), rates, THRESHOLD)
            full_stats = None
            if set(STEPS) <= values.keys():
                full_stats = convergence(np.array(STEPS), np.array([successes[step].mean() for step in STEPS]),
                                         THRESHOLD)
            by_arm[arm][seed] = dict(successes=counts, early=stats,
                                    full_budget=full_stats,
                                    endpoint_contact_tolerances=values[STEPS[-1]][2] if STEPS[-1] in values else {},
                                    episode_outcomes={step: dict(Counter(rows)) for step, rows in outcomes.items()})
            scores_by_step[arm, seed] = successes
            outcomes_by_step[arm, seed] = outcomes
    zero = {}
    root = CUBE/f's{seeds[0]}'
    for arm in ('original', 'recovery_R1'):
        values = panel(root/f'zero_{arm}_S04', root/arm, (0,), cases, resets, gain=0.)
        if values:
            scores, _, _ = values[0]
            zero[arm] = int(scores.sum())
    mapping_cost = label_cost()
    guided_cost = guided_preparation(training, seeds)
    label_collection = mapping_cost['control_steps']
    paired = {}
    for control in ('original', 'guided', 'pure'):
        mapped = 'recovery_R1'
        matched = [s for s in seeds if by_arm[mapped][s]['early'] and by_arm[control][s]['early']]
        thresholds = {}
        onsets = {}
        full_budget_thresholds = {}
        area_by_seed = {}
        for s in matched:
            left, right = (by_arm[arm][s]['early'] for arm in (mapped, control))
            for table, key in ((thresholds, 'confirmation_step'), (onsets, 'sustained_onset_step')):
                a, b = left[key], right[key]
                difference = a-b if a is not None and b is not None else None
                table[s] = dict(recovery=a, comparator=b, difference=difference)
            left_full, right_full = (by_arm[arm][s]['full_budget'] for arm in (mapped, control))
            if left_full is not None and right_full is not None:
                key = 'confirmation_step_sustained_to_end'
                full_budget_thresholds[s] = dict(recovery=left_full[key], comparator=right_full[key])
            differences = np.stack([scores_by_step[mapped, s][step] - scores_by_step[control, s][step]
                                    for step in S04_STEPS])
            area_by_seed[s] = np.trapezoid(differences, S04_STEPS, axis=0)/budget
        areas = {}
        if matched:
            raw = np.stack([area_by_seed[s] for s in matched])
            initial = np.stack([scores_by_step[mapped, s][0]-scores_by_step[control, s][0] for s in matched])
            for label, values in (('auc', raw), ('auc_above_initial', raw-initial)):
                areas[label] = dict(difference=float(values.mean()),
                                    by_seed=dict(zip(matched, values.mean(axis=1), strict=True)),
                                    crossed_bootstrap_95=bootstrap_interval(values) if len(matched) > 1 else None)
        points = {}
        for step in STEPS:
            subset = [s for s in seeds if step in scores_by_step[mapped, s] and step in scores_by_step[control, s]]
            if subset:
                matrix = np.stack([scores_by_step[mapped, s][step]-scores_by_step[control, s][step] for s in subset])
                points[step] = dict(seeds=subset, difference=float(matrix.mean()),
                                    crossed_bootstrap_95=bootstrap_interval(matrix) if len(subset) > 1 else None,
                                    seed_test_p=sign_flip_pvalue(matrix.mean(axis=1)) if subset == seeds else None)
                gained, lost = Counter(), Counter()
                for seed, delta in zip(subset, matrix, strict=True):
                    gained.update(outcomes_by_step[control, seed][step][delta > 0])
                    lost.update(outcomes_by_step[mapped, seed][step][delta < 0])
                points[step].update(gained_by_comparator_outcome=dict(gained), lost_by_recovery_outcome=dict(lost))
        both_reached = {s: t for s, t in thresholds.items() if t['difference'] is not None}
        interaction_cost = None
        if both_reached:
            online_savings = -sum(t['difference'] for t in both_reached.values())
            interaction_cost = dict(
                training_seeds=list(both_reached), online_control_steps_saved=online_savings,
                net_control_steps_saved_after_mapping_training_labels=online_savings-label_collection['training'],
                net_control_steps_saved_after_mapping_training_and_validation_labels=(
                    online_savings-label_collection['training']-label_collection['validation']))
            if control == 'guided':
                interaction_cost['net_control_steps_saved_after_both_data_collections'] = (
                    online_savings + guided_cost['collection_control_steps'] - sum(label_collection.values()))
        paired[control] = dict(confirmed_steps=thresholds, sustained_onset_steps=onsets,
                               restricted_confirmation=restricted_confirmation(
                                   thresholds, budget, registered_seeds=seeds),
                               confirmation_sustained_through_full_budget=dict(
                                   steps_by_seed=full_budget_thresholds,
                                   restricted=restricted_confirmation(full_budget_thresholds, STEPS[-1],
                                                                       registered_seeds=seeds)),
                               threshold_sensitivity=confirmation_sensitivity(early_rates, control, matched, budget),
                               scoring_stage_convergence=scoring_stage_convergence(
                                   outcomes_by_step, control, seeds, budget),
                               endpoint_contact_sensitivity=endpoint_contact_sensitivity(by_arm, control, seeds),
                               training_seconds=compare_training_clocks(development['curves'], control, thresholds, budget),
                               checkpoints=points, early_curve_differences=areas,
                               control_step_savings_on_jointly_reached_seeds=interaction_cost)
        paired[control]['cost_with_data_collection_and_budget_cap'] = restricted_data_cost(
            thresholds, budget, dict(recovery=sum(label_collection.values()),
                                     comparator=guided_cost['collection_control_steps'] if control == 'guided' else 0),
            paired[control]['restricted_confirmation'])
    expected_commits = 2*len(seeds)*len(ARMS) + 2
    complete = (resets['committed_directories'] == expected_commits
                and all(set(values) == set(STEPS) for values in scores_by_step.values()) and len(zero) == 2)
    result = dict(complete=complete, protocol_sha256=digest(S04/'protocol.json'), training_seeds=seeds,
                  historical_model_sha256=model_sha256,
                  cases_per_checkpoint=len(cases), online_steps=list(STEPS), early_horizon=budget, threshold=THRESHOLD,
                  match_unit='training seed and shared test reset', recovery_mapping_cost=mapping_cost,
                  guided_demo_cost=guided_cost,
                  mapping_selection_equivalence=mapping_selection_equivalence(),
                  historical_gpu_successes=historical, online_arms=by_arm, bc_only_is_guided_step_zero=True,
                  hold_and_contact_by_checkpoint=hold_and_contact_summary(by_arm, seeds),
                  reference_only_successes=zero, paired_recovery=paired,
                  long_budget_transition=long_budget_transitions(
                      scores_by_step, outcomes_by_step, verified_steps, seeds, budget),
                  evaluation_directories=dict(committed=resets['committed_directories'], expected=expected_commits),
                  exact_initial_qpos_checkpoints=resets['verified_checkpoints'],
                  completed_checkpoints_without_qpos=resets['without_qpos'],
                  max_abs_qpos_delta_from_historical=resets.get('archived_max_abs_delta'))
    write_report(args.output or CUBE/'s04_all_training_seeds.json', result)
    print(f'S04 complete={complete}. Paired curves through {budget} steps: '
          f'{len(paired["original"]["confirmed_steps"])}/{len(seeds)}',
          flush=True)


if __name__ == '__main__':
    main()
