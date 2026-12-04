"""Recompute S19 cube contrasts against matched retraining and the S02 archive."""

from argparse import ArgumentParser
from collections import Counter
import csv
from fcntl import LOCK_EX, flock
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from report_orca_suite import bootstrap_interval, sign_flip_pvalue
from report_s19_cube import convergence, episode_outcomes
from report_s19_cube_shared_mapping_cost import publish as publish_shared_cost


ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT/'artifacts/orca_benchmark_suite'
ARCHIVE = SUITE/'S02'
CUBE = SUITE/'S19/cube'
RUNS = CUBE/'S02_repeats'
S19_ARMS = ('recovery_R1', 'original', 'pure', 'guided', 'linear', 'unrefined')
ORIGINAL_INPUTS = {
    'model_sha256': 'artifacts/orca_collision_refit/O20_hic53_elliptic/cube.xml',
    'original_reference_sha256': 'artifacts/orca_cube_acquisition/E01_flex50_refinement/candidate_reference.npz',
    'raw_reference_sha256': 'artifacts/orca_collision_refit/O20_hic53_elliptic/reference.npz',
    'dataset_sha256': 'artifacts/orca_cube_acquisition/D01_quality_demos/trajectories.npz',
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text())


def checked_episodes(path, seeds):
    episodes = load_json(path)
    if [row['seed'] for row in episodes] != seeds or any(
            type(row['clean_success30']) is not bool for row in episodes):
        raise ValueError(f'Invalid case panel or clean scoring: {path}')
    return episodes


def case_scores(path, seeds):
    episodes = checked_episodes(path, seeds)
    return np.asarray([row['clean_success30'] for row in episodes], dtype=float)


def archive_panels(protocol):
    panels = {}
    for record in protocol['jobs']:
        if not record['name'].startswith('eval/'):
            continue
        path = ROOT/record['path']
        directory = ARCHIVE/record['name']
        job = load_json(path)
        summary = load_json(directory/'summary.json')
        config = load_json(directory/'run_config.json')
        if (digest(path) != record['sha256'] or summary['job_sha256'] != record['sha256']
                or config['job_sha256'] != record['sha256'] or summary['status'] != 'completed'
                or any(config[key] != job[key] for key in ('seed', 'benchmark', 'method', 'eval_count'))
                or not job['audit']):
            raise ValueError(f'Archived evaluation provenance does not agree: {directory}')
        if job.get('checkpoint') and digest(ROOT/job['checkpoint']) != config['checkpoint_sha256']:
            raise ValueError(f'Archived weight changed: {directory}')
        label = directory.name.rsplit('_s', 1)[0]
        cases = case_scores(directory/'step_000000000/episodes.json', protocol['test_seeds'])
        panels[label, job['benchmark'], job['seed']] = cases
    return panels


def archive_curves(protocol):
    curves = {}
    expected_steps = np.arange(0, protocol['training_steps']+1, 40960)
    for record in protocol['jobs']:
        if not record['name'].startswith('train/'):
            continue
        path = ROOT/record['path']
        run = ARCHIVE/record['name']
        job = load_json(path)
        summary = load_json(run/'summary.json')
        if (digest(path) != record['sha256'] or summary['job_sha256'] != record['sha256']
                or summary['status'] != 'completed' or summary['final_step'] != expected_steps[-1]):
            raise ValueError(f'Historical training completion is not verified: {run}')
        with (run/'metrics.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        steps = np.array([int(row['step']) for row in rows])
        np.testing.assert_array_equal(steps, expected_steps)
        rates = np.array([float(row['success30']) for row in rows])
        for step, rate in zip(steps, rates, strict=True):
            cases = load_json(run/f'step_{step:09d}'/'episodes.json')
            if ([e['seed'] for e in cases] != protocol['dev_seeds']
                    or np.mean([e['success30'] for e in cases]) != rate):
                raise ValueError(f'Archived development score disagrees with paired cases: {run}')
        curves.setdefault(job['method'], {})[job['seed']] = dict(
            legacy_raw=convergence(steps, rates, .75),
            raw_counts=(rates*len(protocol['dev_seeds'])).astype(int).tolist(),
            metrics_sha256=digest(run/'metrics.csv'))
    return curves


def initial_states(path, seeds):
    with np.load(path, allow_pickle=False) as packet:
        qpos = packet['qpos']
        if packet['seeds'].tolist() != seeds or qpos.shape != (len(seeds), 24) or not np.isfinite(qpos).all():
            raise ValueError(f'Invalid frozen nominal reset evidence: {path}')
    return qpos


def completed_points(directory, steps, conditions, seeds, *, residual_gain=1., reset_anchors=None,
                     expected_run=None, failure_stages=None, grasp_diagnostics=None):
    if not (directory/'metrics.csv').exists():
        return {}
    protocol = load_json(directory/'protocol.json')
    run = Path(protocol['run'])
    if (protocol['seeds'] != seeds or protocol['steps'] != steps or protocol['benchmark'] != conditions
            or protocol.get('residual_gain', 1.) != residual_gain):
        raise ValueError(f'New evaluation does not match the frozen panel: {directory}')
    if expected_run is not None:
        config = load_json(expected_run/'run_config.json')
        if ((ROOT/run).resolve() != expected_run.resolve()
                or protocol['reference_sha256'] != config['reference_sha256']
                or protocol.get('raw_reference_sha256') != config.get('raw_reference_sha256')):
            raise ValueError(f'S02 evaluation is bound to the wrong training arm: {directory}')
    for step in steps:
        weight = (run/'params.pkl' if protocol.get('checkpoint_layout') == 'archived_final'
                  else run/f'step_{step:09d}'/'params.pkl')
        if digest(weight) != protocol['checkpoint_sha256'][str(step)]:
            raise ValueError(f'Weight changed after evaluation: {directory}')
    with (directory/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    expected = {(condition, step) for condition in conditions for step in steps}
    keys = {(r['benchmark'], int(r['step'])) for r in rows}
    if len(keys) != len(rows) or not keys <= expected:
        raise ValueError(f'Duplicate or unexpected conditions in {directory}')
    points = {}
    for row in rows:
        condition, step = row['benchmark'], int(row['step'])
        episodes = checked_episodes(directory/f'{condition}_step_{step:09d}.json', seeds)
        values = np.asarray([episode['clean_success30'] for episode in episodes], dtype=float)
        if int(row['count']) != len(seeds) or not np.isclose(values.mean(), float(row['clean_success30'])):
            raise ValueError(f'Case scores disagree with {directory}/metrics.csv')
        if failure_stages is not None:
            stages = episode_outcomes(episodes)
            no_grasp = np.asarray([episode['acquisition_sec'] is None for episode in episodes])
            failure_stages[condition, step] = np.where((stages == 'hold_under_30s') & no_grasp,
                                                       'never_acquired', stages)
        if grasp_diagnostics is not None:
            holds = np.asarray([episode['longest_hold_sec'] for episode in episodes])
            if not np.isfinite(holds).all() or (holds < 0).any():
                raise ValueError(f'Invalid hold duration in {directory} at {condition}/{step}')
            grasp_diagnostics[condition, step] = dict(
                acquired=sum(episode['acquisition_sec'] is not None for episode in episodes),
                held_at_least_30s=int((holds >= 30.).sum()),
                final_valid=sum(episode['final_valid'] for episode in episodes),
                median_hold_sec=float(np.median(holds)))
        reset_file = directory/f'{condition}_step_{step:09d}_initial.npz'
        if protocol.get('save_initial_states') or reset_file.is_file():
            qpos = initial_states(reset_file, seeds)
            if reset_anchors is not None and condition in reset_anchors:
                np.testing.assert_allclose(qpos, reset_anchors[condition], atol=2e-7, rtol=0.)
        points[condition, step] = values
    proof = directory/'complete.json'
    if proof.exists():
        saved = load_json(proof)
        if set(points) != expected or saved['episodes'] != len(expected)*len(seeds):
            raise ValueError(f'Incomplete panel marked complete: {directory}')
    return points


def audited_curve(run, protocol, seed):
    horizon = protocol['training_steps']
    config = load_json(run/'run_config.json')
    summary = load_json(run/'summary.json')
    if (config['seed'] != seed or config['backend'] != 'cpu'
            or config['eval_seeds'] != protocol['dev_seeds'] or summary['final_step'] != horizon
            or summary['status'] != 'completed'):
        raise ValueError(f'Wrong S19 training recipe: {run}')
    with (run/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    steps = np.array([int(row['step']) for row in rows])
    np.testing.assert_array_equal(steps, np.arange(0, horizon+1, 40960))
    raw = np.array([float(row['success30']) for row in rows])
    clean = []
    for step, row, raw_score in zip(steps, rows, raw, strict=True):
        directory = run/f'step_{step:09d}'
        cases = case_scores(directory/'episodes.json', protocol['dev_seeds'])
        episodes = load_json(directory/'episodes.json')
        if (not (directory/'params.pkl').is_file() or not np.isclose(cases.mean(), float(row['clean_success30']))
                or raw_score != np.mean([e['success30'] for e in episodes])):
            raise ValueError(f'Development curve disagrees with the saved cases: {run}')
        clean.append(cases.mean())
    values = np.asarray(clean)
    return dict(clean=convergence(steps, values, .75), legacy_raw=convergence(steps, raw, .75),
                clean_counts=(values*len(protocol['dev_seeds'])).astype(int).tolist(),
                improvement_after_initialization=float(values[-1]-values[0]),
                reference_sha256=config['reference_sha256'], metrics_sha256=digest(run/'metrics.csv'))


def registered_training_inputs(protocol):
    inputs = {name: digest(ROOT/path) for name, path in ORIGINAL_INPUTS.items()}
    for name, path in ORIGINAL_INPUTS.items():
        if inputs[name] != protocol['source_hashes'][path]:
            raise ValueError(f'S02 registered input changed: {path}')
    refinement_path = (ROOT/ORIGINAL_INPUTS['original_reference_sha256']).with_name('report.json')
    refinement = load_json(refinement_path)
    if (refinement['original_reference_sha256'] != inputs['raw_reference_sha256']
            or refinement['model_sha256'] != inputs['model_sha256']):
        raise ValueError('S02 original candidate is detached from the raw reference or model')
    fit = load_json(CUBE/'map_R1/fit.json')
    selected = digest(CUBE/'map_R1/recovery_reference.npz')
    if (fit['source_sha256'] != inputs['original_reference_sha256']
            or selected != fit['methods']['recovery']['ref_sha256']):
        raise ValueError('S02 R1 reference does not come from the registered video reference')
    return dict(inputs, r1_reference_sha256=selected, refinement_report_sha256=digest(refinement_path),
                source_sequence=refinement['source_sequence'])


def verify_s02_training_arm(run, arm, protocol, inputs):
    config = load_json(run/'run_config.json')
    recipe_key = {'pure': 'ppo', 'original': 'residual', 'recovery_R1': 'residual'}.get(arm, arm)
    method = arm if arm in ('pure', 'guided') else 'residual'
    variant = arm if arm in ('linear', 'unrefined') else 'video'
    reference = 'r1_reference_sha256' if arm == 'recovery_R1' else 'original_reference_sha256'
    expected = dict(task='cube', method=method, variant=variant, steps=protocol['training_steps'],
                    checkpoint_interval=40_960, eval_benchmark='B0_nominal', training_benchmark='B0_nominal',
                    shaping=1., height_weight=0., push_train=False, base_checkpoint=None,
                    model_sha256=inputs['model_sha256'], reference_sha256=inputs[reference],
                    **protocol['recipes'][recipe_key])
    if arm == 'guided':
        expected.update(dataset_sha256=inputs['dataset_sha256'], bc_updates=4_000)
    if arm == 'unrefined' and 'raw_reference_sha256' in config:
        expected['raw_reference_sha256'] = inputs['raw_reference_sha256']
    changed = [name for name, value in expected.items() if name not in config or config[name] != value]
    if changed:
        raise ValueError(f'S02 training binding differs at {run}: {", ".join(changed)}')


def threshold_pairs(curves_by_arm, key='clean'):
    mapped = curves_by_arm.get('recovery_R1', {})
    results = {}
    for control, curves in curves_by_arm.items():
        if control == 'recovery_R1':
            continue
        seeds = sorted(mapped.keys() & curves.keys())
        comparison = {}
        for seed in seeds:
            if key not in mapped[seed] or key not in curves[seed]:
                continue
            left_curve, right_curve = mapped[seed][key], curves[seed][key]
            left, right = left_curve['first_confirmed_step'], right_curve['first_confirmed_step']
            auc_delta = left_curve['auc']-right_curve['auc']
            first_delta = left_curve['first']-right_curve['first']
            last_delta = left_curve['last']-right_curve['last']
            comparison[seed] = dict(mapped_steps=left, comparator_steps=right,
                                    mapped_confirmation_step=left_curve['confirmation_step'],
                                    comparator_confirmation_step=right_curve['confirmation_step'],
                                    mapped_confirmation_sustained_to_end=left_curve['confirmation_step_sustained_to_end'],
                                    comparator_confirmation_sustained_to_end=right_curve['confirmation_step_sustained_to_end'],
                                    both_reached=left is not None and right is not None,
                                    mapped_zero_step=left == 0, comparator_zero_step=right == 0,
                                    normalized_auc_difference=auc_delta,
                                    initial_success_difference=first_delta,
                                    final_success_difference=last_delta,
                                    auc_difference_above_initial=auc_delta-first_delta,
                                    change_in_success_difference=last_delta-first_delta,
                                    step_difference=left-right if left is not None and right is not None else None)
        if comparison:
            results[control] = comparison
    return results


def independent_convergence_summary(paired_curves, horizon):
    comparisons = {}
    score_effects = ('initial_success_difference', 'final_success_difference', 'normalized_auc_difference',
                     'auc_difference_above_initial', 'change_in_success_difference')
    for arm, rows in paired_curves.items():
        paired = list(rows.values())
        mapped = [row['mapped_confirmation_step'] for row in paired]
        control = [row['comparator_confirmation_step'] for row in paired]
        mapped_stable = [row['mapped_confirmation_sustained_to_end'] for row in paired]
        control_stable = [row['comparator_confirmation_sustained_to_end'] for row in paired]
        mapped_capped = np.asarray([horizon if step is None else step for step in mapped])
        control_capped = np.asarray([horizon if step is None else step for step in control])
        effects = {name: np.asarray([row[name] for row in paired]) for name in score_effects}
        effects['capped_confirmation_difference_steps'] = mapped_capped-control_capped
        comparisons[arm] = dict(
            training_seeds=list(rows), threshold=.75, horizon_steps=horizon,
            confirmed_count=dict(recovery_R1=sum(step is not None for step in mapped),
                                 comparator=sum(step is not None for step in control)),
            sustained_to_end_count=dict(recovery_R1=sum(step is not None for step in mapped_stable),
                                        comparator=sum(step is not None for step in control_stable)),
            capped_mean_confirmation_steps=dict(recovery_R1=float(mapped_capped.mean()),
                                                comparator=float(control_capped.mean())),
            effects={name: dict(mean=float(values.mean()), training_seed_bootstrap_95=(
                bootstrap_interval(values[:, None]) if len(paired) > 1 else None))
                for name, values in effects.items()})
    return comparisons


def contrasts(mapped, controls, seeds, conditions):
    rows = {}
    for control in sorted({key[0] for key in controls}):
        shared = {}
        for condition in conditions:
            keys = [seed for seed in seeds if (condition, seed) in mapped and
                    (control, condition, 1001 if control.startswith('zero_') else seed) in controls]
            if not keys:
                continue
            left = np.stack([mapped[condition, seed] for seed in keys])
            right = np.stack([controls[control, condition, 1001 if control.startswith('zero_') else seed]
                              for seed in keys])
            delta = left-right
            shared[condition] = dict(training_seeds=keys, cases_per_seed=left.shape[1],
                original_control_has_training_seeds=not control.startswith('zero_'),
                mapped_counts=left.sum(axis=1).astype(int).tolist(),
                comparator_counts=right.sum(axis=1).astype(int).tolist(),
                difference=float(delta.mean()), crossed_bootstrap_95=bootstrap_interval(delta),
                seed_test_p=sign_flip_pvalue(delta.mean(axis=1)) if len(keys) == len(seeds) else None)
        rows[control] = shared
    return rows


def failure_stage_change(stages, arm, nominal_condition, disturbed_condition, seeds):
    nominal = np.stack([stages[arm, nominal_condition, seed] for seed in seeds])
    disturbed = np.stack([stages[arm, disturbed_condition, seed] for seed in seeds])
    change = Counter(disturbed.ravel())
    change.subtract(Counter(nominal.ravel()))
    change.pop('success', None)
    lost = (nominal == 'success') & (disturbed != 'success')
    regained = (nominal != 'success') & (disturbed == 'success')
    return dict(change_in_failures=dict(change), losses_by_disturbed_stage=dict(Counter(disturbed[lost])),
                gains_by_nominal_stage=dict(Counter(nominal[regained])))


def disturbance_sensitivity(mapped, controls, stages, seeds, conditions):
    """Compare each change from nominal on the same training and reset seeds."""
    nominal = 'B0_nominal'
    comparisons = {}
    for arm in sorted({key[0] for key in controls}):
        by_condition = {}
        for condition in conditions:
            if condition == nominal:
                continue
            matched = [seed for seed in seeds
                       if all((name, seed) in mapped and (arm, name, seed) in controls
                              for name in (nominal, condition))]
            if not matched:
                continue
            left = np.stack([mapped[condition, seed]-mapped[nominal, seed] for seed in matched])
            right = np.stack([controls[arm, condition, seed]-controls[arm, nominal, seed] for seed in matched])
            delta = left-right
            recovery = failure_stage_change(stages, 'recovery_R1', nominal, condition, matched)
            baseline = failure_stage_change(stages, arm, nominal, condition, matched)
            excess_failures = Counter(recovery['change_in_failures'])
            excess_failures.subtract(baseline['change_in_failures'])
            if sum(excess_failures.values()) != -int(delta.sum()):
                raise ValueError(f'Failure stages and success change disagree for {arm}/{condition}')
            by_condition[condition] = dict(training_seeds=matched, cases_per_seed=delta.shape[1],
                                           mapped_change=float(left.mean()), comparator_change=float(right.mean()),
                                           difference_in_change=float(delta.mean()),
                                           interval_95=bootstrap_interval(delta),
                                           interval_scope='training_seeds_and_cases' if len(matched) > 1 else 'cases',
                                           failure_stage_changes=dict(mapped=recovery, comparator=baseline,
                                                                      excess_failures=dict(excess_failures)))
        if by_condition:
            comparisons[arm] = by_condition
    return comparisons


def terminal_stage_comparisons(stages, seeds, conditions):
    """Count which failures change to and from strict success in matched cases."""
    comparisons = {}
    for control in S19_ARMS[1:]:
        for condition in conditions:
            matched = [seed for seed in seeds if all((arm, condition, seed) in stages
                       for arm in ('recovery_R1', control))]
            if not matched:
                continue
            left, right = (np.stack([stages[arm, condition, seed] for seed in matched])
                           for arm in ('recovery_R1', control))
            gained = (left == 'success') & (right != 'success')
            lost = (left != 'success') & (right == 'success')
            comparisons.setdefault(control, {})[condition] = dict(
                training_seeds=matched, cases_per_seed=left.shape[1],
                mapped_outcomes=dict(Counter(left.ravel())), comparator_outcomes=dict(Counter(right.ravel())),
                gained_by_comparator_outcome=dict(Counter(right[gained])),
                lost_by_mapped_outcome=dict(Counter(left[lost])))
    return comparisons


def compare_half_gain(half_gain, full_gain, half_stages, full_stages, seeds):
    """Measure a replay-only action-gain intervention on each learned R1 checkpoint."""
    condition = 'B0_nominal'
    matched = [seed for seed in seeds if (condition, seed) in half_gain and (condition, seed) in full_gain]
    if not matched:
        return None
    left, right = (np.stack([scores[condition, seed] for seed in matched]) for scores in (half_gain, full_gain))
    delta = left-right
    gained, lost = delta > 0, delta < 0
    full_failures = np.stack([full_stages['recovery_R1', condition, seed] for seed in matched])
    half_failures = np.stack([half_stages[condition, seed] for seed in matched])
    return dict(training_seeds=matched, cases_per_training_seed=delta.shape[1],
                half_gain_counts=left.sum(axis=1).astype(int).tolist(),
                full_gain_counts=right.sum(axis=1).astype(int).tolist(),
                half_gain_minus_full=float(delta.mean()),
                crossed_bootstrap_95=bootstrap_interval(delta),
                gained_by_full_gain_failure=dict(Counter(full_failures[gained])),
                lost_by_half_gain_failure=dict(Counter(half_failures[lost])))


def push_flags(directory, budget, seeds, *, condition='B5_push'):
    path = directory/f'{condition}_step_{budget:09d}.json'
    episodes = load_json(path)
    keys = ('valid_before_push', 'valid_one_second_after_push', 'clean_success30')
    if condition == 'B5_push':
        keys += ('clean_recovery',)
    if ([row['seed'] for row in episodes] != seeds or
            any(type(row[key]) is not bool for row in episodes for key in keys)):
        raise ValueError(f'Invalid S02 pulse evidence: {path}')
    flags = {key: np.asarray([row[key] for row in episodes]) for key in keys}
    if condition == 'B0_nominal':
        return flags
    impulse = np.asarray([row['impulse_ns'] for row in episodes])
    if not np.isfinite(impulse).all():
        raise ValueError(f'Invalid S02 pulse impulse: {path}')
    flags['full_pulse'] = np.isclose(impulse, .15*.2, atol=1e-7, rtol=1e-5)
    if np.any(flags['clean_recovery'] & ~flags['full_pulse']):
        raise ValueError(f'S02 clean recovery used an incomplete pulse: {path}')
    return flags


def push_vs_nominal(pushes, nominal, terminal_resets, seeds):
    """Replay the same weights on the same registered reset with and without the impulse."""
    def changes(without, with_push):
        return dict(cases=len(with_push), without_push=int(without.sum()), with_push=int(with_push.sum()),
                    gained=int((with_push & ~without).sum()), lost=int((without & ~with_push).sum()))

    result = {}
    for arm, panels in pushes.items():
        for seed in seeds:
            if seed not in panels or seed not in nominal.get(arm, {}):
                continue
            no_push, push = nominal[arm][seed], panels[seed]
            common = no_push['valid_before_push'] & push['valid_before_push'] & push['full_pulse']
            reset_checks = terminal_resets.get(arm, {}).get(seed, ())
            result.setdefault(arm, {})[seed] = dict(
                archive_qpos_verified_for_both={'B0_nominal', 'B5_push'}.issubset(reset_checks),
                one_second_after_given_both_valid_before=changes(
                    no_push['valid_one_second_after_push'][common], push['valid_one_second_after_push'][common]),
                strict_success30=changes(no_push['clean_success30'], push['clean_success30']))
    return result


def pooled_push_controls(pairs, seeds):
    shared = [seed for seed in seeds if all(seed in pairs.get(arm, {}) for arm in S19_ARMS)]
    if not shared:
        return dict(training_seeds=[], by_arm={})
    stages = ('one_second_after_given_both_valid_before', 'strict_success30')
    fields = ('cases', 'without_push', 'with_push', 'gained', 'lost')
    arms = {}
    for arm in S19_ARMS:
        rows = pairs[arm]
        pooled = {stage: {field: sum(rows[seed][stage][field] for seed in shared) for field in fields}
                  for stage in stages}
        pooled['archive_qpos_verified_training_seeds'] = [
            seed for seed in shared if rows[seed]['archive_qpos_verified_for_both']]
        arms[arm] = pooled
    return dict(training_seeds=shared, by_arm=arms)


def push_comparisons(pushes, seeds):
    arms = {arm: {seed: {name: int(flags.sum()) for name, flags in outcome.items()}
                  for seed, outcome in panels.items()} for arm, panels in pushes.items()}
    mapped = pushes.get('recovery_R1', {})
    comparisons = {}
    for arm, panels in pushes.items():
        if arm == 'recovery_R1':
            continue
        matched = [seed for seed in seeds if seed in mapped and seed in panels]
        if not matched:
            continue
        counts = {}
        for seed in matched:
            left, right = mapped[seed], panels[seed]
            common = (left['valid_before_push'] & right['valid_before_push'] &
                      left['full_pulse'] & right['full_pulse'])
            after_left = left['valid_one_second_after_push'][common]
            after_right = right['valid_one_second_after_push'][common]
            counts[seed] = dict(cases=int(common.sum()), mapped_valid=int(after_left.sum()),
                                comparator_valid=int(after_right.sum()),
                                gained=int((after_left & ~after_right).sum()),
                                lost=int((~after_left & after_right).sum()))
        endpoints = ('clean_recovery', 'clean_success30')
        effects = {}
        for name in endpoints:
            delta = np.stack([mapped[seed][name].astype(float)-panels[seed][name] for seed in matched])
            effects[name] = dict(difference=float(delta.mean()), interval_95=bootstrap_interval(delta),
                                 interval_scope='training_seeds_and_cases' if len(matched) > 1 else 'cases')
        comparisons[arm] = dict(training_seeds=matched, one_second_after_given_both_valid_before=counts,
                                unconditional_effects=effects)
    return dict(expected_impulse_ns=.15*.2, arms=arms, mapped_vs_controls=comparisons)


def label_cost():
    fit_path = CUBE/'map_R1/fit.json'
    fit = load_json(fit_path)
    costs = {}
    times = {}
    for label, paths in (('training', fit['train_label_sha256']), ('validation', fit['validation_label_sha256'])):
        costs[label] = 0
        times[label] = 0.
        for name, expected in paths.items():
            folder = ROOT/name
            if digest(folder/'labels.jsonl') != expected:
                raise ValueError(f'The mapping label source has changed: {folder}')
            completion = load_json(folder/'complete.json')
            costs[label] += completion['simulator_control_steps']
            times[label] += completion['evaluation_seconds']
    return dict(shared_across_training_seeds=True, fit_sha256=digest(fit_path), control_steps=costs,
                label_evaluation_seconds=times, fit_elapsed_sec=fit['elapsed_sec'])


def compare_archived_replays(archival, budget, cases):
    result = {}
    root = RUNS/'s1001'
    for arm in ('guided', 'residual'):
        directory = root/f'replayed_archived_{arm}'
        values = completed_points(directory, [budget], ['B0_nominal', 'B5_push'], cases)
        if values:
            provenance = load_json(directory/'protocol.json')
            if Path(provenance['run']).resolve() != (ARCHIVE/'train'/f'{arm}_s1001').resolve():
                raise ValueError(f'CPU replay binds a different archived checkpoint: {directory}')
        for (condition, _), replay in values.items():
            legacy = archival[arm, condition, 1001]
            result.setdefault(arm, {})[condition] = dict(
                archived_gpu_successes=int(legacy.sum()), same_weight_cpu_successes=int(replay.sum()),
                cases=len(cases), paired_difference=float((replay-legacy).mean()))
    return result


def independent_curve(root, arm, final_cases, budget, seeds, anchor, *, verified_terminal_reset, terminal_grasp):
    early_steps = list(range(0, budget, 40960))
    directory = root/f'heldout_{arm}_nominal_curve_start'
    early_grasp = {}
    early = completed_points(directory, early_steps, ['B0_nominal'], seeds, reset_anchors={'B0_nominal': anchor},
                             expected_run=root/arm, grasp_diagnostics=early_grasp)
    scores = {step: int(values.sum()) for (_, step), values in early.items()}
    grasp = {step: info for (_, step), info in early_grasp.items()}
    if final_cases is not None:
        scores[budget] = int(final_cases.sum())
        grasp[budget] = terminal_grasp
    ordered = [*early_steps, budget]
    verified = {step: values for (condition, step), values in early.items()
                if (directory/f'{condition}_step_{step:09d}_initial.npz').is_file()}
    result = dict(counts=scores, complete=set(scores) == set(ordered), cases=len(seeds),
                  archive_qpos_verified_at_early_steps=sorted(verified),
                  archive_qpos_verified_at_terminal=verified_terminal_reset,
                  grasp_by_step=grasp)
    if result['complete']:
        result['summary'] = convergence(np.array(ordered),
                                        np.array([scores[step] for step in ordered])/len(seeds), .75)
        result['best_minus_terminal_successes'] = max(scores.values())-scores[budget]
    if verified_terminal_reset:
        verified[budget] = final_cases
    return result, verified


def prefix_effects(delta, steps):
    initial, last = delta[:, 0], delta[:, -1]
    area = np.trapezoid(delta, steps, axis=1)/steps[-1]
    return dict(initial=initial, last=last, normalized_auc=area, auc_above_initial=area-initial)


def paired_early_prefix(curves, budget):
    """Compare contiguous, reset-verified prefixes within seeds and at common horizons."""
    mapped = curves.get('recovery_R1', {})
    registered = (*range(0, budget, 40_960), budget)
    comparisons, matched_horizons = {}, {}
    for control, runs in curves.items():
        if control == 'recovery_R1':
            continue
        by_horizon = {}
        for seed in sorted(mapped.keys() & runs.keys()):
            points = []
            for step in registered:
                if step not in mapped[seed] or step not in runs[seed]:
                    break
                points.append(step)
            if len(points) < 2:
                continue
            left, right = (np.stack([curve[seed][step] for step in points]) for curve in (mapped, runs))
            effects = prefix_effects((left-right)[None], points)
            comparisons.setdefault(control, {})[seed] = dict(
                steps=points, cases_per_step=left.shape[1],
                mapped_counts=left.sum(axis=1).astype(int).tolist(),
                control_counts=right.sum(axis=1).astype(int).tolist(),
                effects={name: dict(difference=float(value.mean()), case_bootstrap_95=bootstrap_interval(value))
                         for name, value in effects.items()})
            for length, horizon in enumerate(points[1:], start=2):
                by_horizon.setdefault(horizon, {})[seed] = (left[:length], right[:length])
        for horizon, rows in sorted(by_horizon.items()):
            steps = registered[:registered.index(horizon)+1]
            left = np.stack([pair[0] for pair in rows.values()])
            right = np.stack([pair[1] for pair in rows.values()])
            effects = prefix_effects(left-right, steps)
            effects['gain_above_initial'] = effects['last']-effects['initial']
            matched_horizons.setdefault(control, {})[horizon] = dict(
                steps=steps, training_seeds=list(rows), cases_per_training_seed=left.shape[-1],
                mapped_counts=left.sum(axis=(0, 2)).astype(int).tolist(),
                control_counts=right.sum(axis=(0, 2)).astype(int).tolist(),
                effects={name: dict(difference=float(value.mean()), interval_95=bootstrap_interval(value),
                                    interval_scope='training_seeds_and_cases' if len(rows) > 1 else 'cases')
                         for name, value in effects.items()})
    return comparisons, matched_horizons


def paired_nominal_endpoint_gains(curves, budget):
    """Measure improvement from initialization on the same verified test cases."""
    mapped = curves.get('recovery_R1', {})
    steps = (0, budget)
    comparisons = {}
    for control, runs in curves.items():
        if control == 'recovery_R1':
            continue
        seeds = [seed for seed in sorted(mapped.keys() & runs.keys())
                 if all(step in mapped[seed] and step in runs[seed] for step in steps)]
        if not seeds:
            continue
        left, right = (np.asarray([[source[seed][step] for step in steps] for seed in seeds])
                       for source in (mapped, runs))
        initial, last = (left-right).transpose(1, 0, 2)
        effects = dict(initial=initial, last=last, gain_above_initial=last-initial)
        interval_scope = 'training_seeds_and_cases' if len(seeds) > 1 else 'cases'
        comparisons[control] = dict(
            steps=list(steps), training_seeds=seeds, cases_per_training_seed=left.shape[-1],
            mapped_counts_by_seed=left.sum(axis=-1).astype(int).tolist(),
            control_counts_by_seed=right.sum(axis=-1).astype(int).tolist(),
            initial_success_strata=initial_success_strata(left, right),
            effects={name: dict(difference=float(value.mean()), interval_95=bootstrap_interval(value),
                                interval_scope=interval_scope) for name, value in effects.items()})
    return comparisons


def initial_success_strata(mapped, control):
    """Compare endpoint scores on cases grouped by the two initialization scores."""
    mapped_initial, mapped_final = np.asarray(mapped, dtype=bool).transpose(1, 0, 2)
    control_initial, control_final = np.asarray(control, dtype=bool).transpose(1, 0, 2)
    strata = dict(neither_initially_successful=~mapped_initial & ~control_initial,
                  mapped_only_initially_successful=mapped_initial & ~control_initial,
                  control_only_initially_successful=~mapped_initial & control_initial,
                  both_initially_successful=mapped_initial & control_initial)
    return {
        name: dict(cases=int(mask.sum()), mapped_endpoint_success=int((mask & mapped_final).sum()),
                   control_endpoint_success=int((mask & control_final).sum()),
                   mapped_only_endpoint_success=int((mask & mapped_final & ~control_final).sum()),
                   control_only_endpoint_success=int((mask & ~mapped_final & control_final).sum()))
        for name, mask in strata.items()
    }


def report():
    path = ARCHIVE/'protocol.json'
    protocol = load_json(path)
    inputs = registered_training_inputs(protocol)
    seeds, cases, conditions = (protocol[k] for k in ('train_seeds', 'test_seeds', 'benchmark_names'))
    legacy = archive_panels(protocol)
    anchors = {condition: initial_states(ARCHIVE/'eval'/condition/'residual_s1001/step_000000000/initial_states.npz', cases)
               for condition in conditions}
    budget = protocol['training_steps']
    mapped, current, development, heldout = {}, {}, {}, {}
    verified_curves = {}
    half_gain, half_stages = {}, {}
    pushes, nominal_push_controls = {}, {}
    terminal_stages, terminal_resets = {}, {}
    np.testing.assert_array_equal(anchors['B0_nominal'], anchors['B5_push'])
    for seed in seeds:
        root = RUNS/f's{seed}'
        for arm in S19_ARMS:
            run = root/arm
            if not (run/'summary.json').exists():
                continue
            verify_s02_training_arm(run, arm, protocol, inputs)
            development.setdefault(arm, {})[seed] = audited_curve(run, protocol, seed)
            failure_stages = {}
            endpoint_grasp = {}
            endpoint = root/f'heldout_{arm}'
            values = completed_points(endpoint, [budget], conditions, cases, expected_run=run,
                                      failure_stages=failure_stages, reset_anchors=anchors,
                                      grasp_diagnostics=endpoint_grasp)
            saved_resets = [condition for condition, step in values
                            if (endpoint/f'{condition}_step_{step:09d}_initial.npz').is_file()]
            if saved_resets:
                terminal_resets.setdefault(arm, {})[seed] = saved_resets
            terminal_stages.update({(arm, condition, seed): phases
                                    for (condition, _), phases in failure_stages.items()})
            curve, verified = independent_curve(root, arm, values.get(('B0_nominal', budget)), budget, cases,
                                                anchors['B0_nominal'],
                                                verified_terminal_reset='B0_nominal' in saved_resets,
                                                terminal_grasp=endpoint_grasp.get(('B0_nominal', budget)))
            heldout.setdefault(arm, {})[seed] = curve
            verified_curves.setdefault(arm, {})[seed] = verified
            if ('B5_push', budget) in values:
                pushes.setdefault(arm, {})[seed] = push_flags(root/f'heldout_{arm}', budget, cases)
                if ('B0_nominal', budget) in values:
                    nominal_push_controls.setdefault(arm, {})[seed] = push_flags(
                        endpoint, budget, cases, condition='B0_nominal')
            for (condition, _), point in values.items():
                if arm == 'recovery_R1':
                    mapped[condition, seed] = point
                else:
                    current[arm, condition, seed] = point
        stages = {}
        half = completed_points(root/'heldout_recovery_R1_half_gain', [budget], ['B0_nominal'], cases,
                                residual_gain=.5, expected_run=root/'recovery_R1',
                                reset_anchors=anchors, failure_stages=stages)
        for (condition, _), point in half.items():
            half_gain[condition, seed] = point
            half_stages[condition, seed] = stages[condition, budget]
    missing = [{'seed': seed, 'condition': c} for seed in seeds for c in conditions if (c, seed) not in mapped]
    zero = completed_points(RUNS/'s1001/heldout_R1_zero_correction', [0], conditions, cases, residual_gain=0.,
                            expected_run=RUNS/'s1001/recovery_R1')
    calibration = compare_archived_replays(legacy, budget, cases)
    arm_count = len(seeds)*len(S19_ARMS)
    counts = {
        'training_runs': (sum(map(len, development.values())), arm_count),
        'independent_nominal_curves': (sum(curve['complete'] for values in heldout.values()
                                          for curve in values.values()), arm_count),
        'matched_terminal_panels': (len(mapped)+len(current), arm_count*len(conditions)),
        'reference_only_panels': (len(zero), len(conditions)),
        'half_gain_nominal_panels': (len(half_gain), len(seeds)),
        'archived_weight_calibration_panels': (sum(map(len, calibration.values())), 4),
    }
    coverage = {name: dict(verified=verified, expected=expected) for name, (verified, expected) in counts.items()}
    independent_pairs = threshold_pairs(heldout, key='summary')
    individual_prefixes, matched_prefixes = paired_early_prefix(verified_curves, budget)
    cost = label_cost()
    convergence_rows = independent_convergence_summary(independent_pairs, budget)
    no_push_pairs = push_vs_nominal(pushes, nominal_push_controls, terminal_resets, seeds)
    if 'original' in convergence_rows:
        comparison = convergence_rows['original']
        amortized_cost = sum(cost['control_steps'].values())/len(comparison['training_seeds'])
        online = comparison['capped_mean_confirmation_steps']
        total = online['recovery_R1']+amortized_cost
        comparison['capped_mean_including_r1_label_steps'] = dict(
            r1_label_steps_per_seed=amortized_cost, recovery_R1=total, original=online['comparator'],
            difference=total-online['comparator'])
    return dict(complete=all(a == b for a, b in counts.values()), coverage=coverage,
                protocol_sha256=digest(path), registered_training_inputs=inputs,
                training_seeds=seeds, testing_seeds=cases,
                online_budget=budget, development=development, independent_nominal_curves=heldout,
                independent_early_prefix_differences=individual_prefixes,
                independent_early_prefix_matched_seeds=matched_prefixes,
                independent_nominal_endpoint_gains=paired_nominal_endpoint_gains(verified_curves, budget),
                development_threshold_pairs=threshold_pairs(development), label_cost=cost,
                independent_threshold_pairs=independent_pairs,
                independent_convergence_summary=convergence_rows,
                historical_development_raw_only=archive_curves(protocol),
                archived_final_same_weight_cpu_replay=calibration,
                zero_correction_counts={condition: int(point.sum()) for (condition, _), point in zero.items()},
                half_gain_counts={seed: int(point.sum()) for (_, seed), point in half_gain.items()},
                half_gain_vs_full=compare_half_gain(half_gain, mapped, half_stages, terminal_stages, seeds),
                mapped_panel_complete=not missing, missing_mapped_cases=missing,
                single_push_recovery=dict(push_comparisons(pushes, seeds), paired_no_push_controls=no_push_pairs,
                                          pooled_no_push_controls=pooled_push_controls(no_push_pairs, seeds)),
                cpu_matched=contrasts(mapped, current, seeds, conditions),
                cpu_terminal_archived_qpos_verified=terminal_resets,
                cpu_terminal_failure_stages=terminal_stage_comparisons(terminal_stages, seeds, conditions),
                cpu_disturbance_sensitivity=disturbance_sensitivity(mapped, current, terminal_stages, seeds, conditions),
                archival_gpu_comparison=contrasts(mapped, legacy, seeds, conditions))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.output.with_name(f'.{args.output.name}.lock').open('a') as lock:
        flock(lock, LOCK_EX)
        outcome = report()
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(outcome, indent=2)+'\n')
        temporary.replace(args.output)
        s04 = CUBE/'s04_all_training_seeds.json'
        if (args.output.resolve() == RUNS/'cube_matrix.json'
                and outcome['independent_convergence_summary'].get('original')
                and s04.is_file() and load_json(s04).get('complete') is True):
            publish_shared_cost(CUBE)
    print('mapped panels left:', len(outcome['missing_mapped_cases']), flush=True)


if __name__ == '__main__':
    main()
