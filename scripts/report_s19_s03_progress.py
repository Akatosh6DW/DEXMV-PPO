"""Audit every planned S03 panel and compare the completed same-reset replays."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from audit_orca_s03 import verify_trace
from report_orca_suite import bootstrap_interval, sign_flip_pvalue
from report_s19_cube import episode_outcomes, paired
from report_s19_s03_transfer import CONDITIONS, read_arm
from run_s19_early_cube import ARMS, CUBE, ROOT, S03, digest, frozen, ppo_equivalence, read, s03_runs
from supplement_orca_s03_quality import describe


ZERO_ARMS = dict(original='original_zero', recovery_R1='recovery_R1_zero', guided='bc')
LEARNED_ARMS = ('recovery_R1', 'original', 'guided', 'pure')
ONLINE_BUDGETS = (163_840, 655_360)
THRESHOLD = .75
CONTACT_TOLERANCES_MM = (2, 3, 4, 5)
PULSE_FLAGS = ('valid_before_push', 'valid_one_second_after_push', 'clean_success30')
GRASP_PHASES = ('never_acquired', 'acquired_under_30s', 'held_30s_failed_strict', 'strict_success')
# The frozen hand contributes 17 positions. The cube's free joint follows it.
DISTURBANCE_RESET_QPOS = {'B1_position': (17, 18), 'B2_yaw': (20, 21, 22, 23),
                          'B3_friction': (), 'B4_mass': (), 'B5_push': ()}


def contact_quality(rows, outcomes):
    flags = ('success30', 'substep_forbidden', 'clean_success30')
    serial = [dict(row, **{key: str(row[key]) for key in flags}) for row in rows]
    thresholds, continuous = describe(serial)
    holds = np.asarray([row['longest_hold_sec'] for row in rows], dtype=float)
    acquired = sum(row['acquisition_sec'] is not None for row in rows)
    grasp = dict(acquired=int(acquired), held_at_least_30s=int((holds >= 30.).sum()),
                 hold_median_sec=float(np.median(holds)), hold_max_sec=float(holds.max()))
    return dict(thresholds=thresholds, continuous=continuous, grasp=grasp,
                strict_score_outcomes=dict(Counter(outcomes.values())))


def feedback_action_summary(rows, force_n):
    steps = np.asarray([row['common_post_push_steps'] for row in rows])
    rms = [row['feedback_change_rms_rad'] for row in rows if row['common_post_push_steps']]
    return dict(push_force_n=force_n, cases=len(rows), cases_with_common_post_push_steps=len(rms),
                common_post_push_steps_range=[int(steps.min()), int(steps.max())],
                rms_rad_quantiles=dict(zip(('min', 'median', 'p95', 'max'),
                    np.quantile(rms, (0, .5, .95, 1)).tolist(), strict=True)) if rms else None)


def feedback_continuous_change(rows):
    """Measure continuous feedback effects on the same four-way paired resets."""
    modes = ('nominal_closed', 'nominal_replay', 'pushed_closed', 'pushed_replay')
    seeds = [row['seed'] for row in rows[modes[0]]]
    if any([row['seed'] for row in rows[mode]] != seeds for mode in modes[1:]):
        raise ValueError('Continuous feedback outcomes require the same ordered cases in all four modes')
    metrics = {'longest_hold_sec': ('longest_hold_sec', 1.),
               'post_release_penetration_mm': ('post_release_penetration_m', 1000.),
               'substep_force_peak_n': ('substep_force_peak_n', 1.)}
    result = {}
    for name, (field, scale) in metrics.items():
        values = np.asarray([[row[field] for row in rows[mode]] for mode in modes], dtype=float)*scale
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite continuous feedback outcome: {field}')
        nominal_closed, nominal_replay, pushed_closed, pushed_replay = values
        nominal = nominal_closed-nominal_replay
        pushed = pushed_closed-pushed_replay
        result[name] = {}
        for context, difference in (('nominal', nominal), ('pushed', pushed), ('push_specific', pushed-nominal)):
            low, median, high = np.quantile(difference, (.05, .5, .95)).tolist()
            result[name][context] = dict(median=median, p05=low, p95=high,
                                         max_abs=float(np.max(np.abs(difference))))
    return dict(cases=len(seeds), closed_minus_replay=result)


def audit_feedback_block(block, seeds, episodes, diagnostics, force):
    config = read(block/'run_config.json')
    flags = dict(nominal_active_trajectory_exact=True, pre_push_active_trajectory_exact=True,
                 replay_actions_exact=True, post_source_terminal='zero residual')
    if config.get('replay_audit') != flags:
        raise ValueError(f'Missing paired replay assertions: {block}')
    with np.load(block/'nominal_recorded_actions.npz', allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['seeds'], seeds)
        actions, active = archive['actions'], archive['active']
    if (actions.shape != (len(seeds), 800, 17) or actions.dtype != np.float32
            or active.shape != actions.shape[:2] or active.dtype != bool or not np.isfinite(actions).all()
            or not np.all(active[:, 0]) or np.any(np.diff(active.astype(np.int8), axis=1) > 0)
            or np.any(actions[~active])):
        raise ValueError(f'Invalid recorded residual actions: {block}')
    np.testing.assert_array_equal(active.sum(axis=1), [row['recorded_source_active_steps'] for row in diagnostics])
    paths = {mode: block/mode/'preview_trajectories.npz' for mode in episodes}
    present = {mode for mode, path in paths.items() if path.is_file()}
    if not present:
        return 0, []
    if present != paths.keys():
        raise ValueError(f'Incomplete saved counterfactual trajectories: {block}')
    count = min(4, len(seeds))
    traces = {}
    for mode, path in paths.items():
        with np.load(path, allow_pickle=False) as archive:
            traces[mode] = trace = dict(archive)
        verify_trace(trace, episodes[mode][:count], config, force if mode.startswith('pushed_') else 0.)
    nominal, replay, pushed, fixed = (traces[mode] for mode in
                                      ('nominal_closed', 'nominal_replay', 'pushed_closed', 'pushed_replay'))
    np.testing.assert_array_equal(nominal['active'], active[:count])
    np.testing.assert_array_equal(np.where(nominal['active'][..., None], nominal['policy_action'], 0), actions[:count])
    for trace, length in ((replay, 800), (pushed, 200), (fixed, 200)):
        mask = nominal['active'][:, :length]
        for key in ('qpos', 'qvel', 'ctrl', 'mocap', 'alive', 'substep_penetration', 'hold'):
            np.testing.assert_array_equal(nominal[key][:, :length][mask], trace[key][:, :length][mask],
                                          err_msg=f'Mismatched counterfactual prefix in {block}: {key}')
    for trace in (replay, fixed):
        np.testing.assert_array_equal(trace['policy_action'], actions[:count])
    np.testing.assert_array_equal(pushed['push'], fixed['push'])
    common = nominal['active'] & pushed['active'] & fixed['active']
    common[:, :200] = False
    delta = pushed['requested_residual'] - fixed['requested_residual']
    for mask, change, row in zip(common, delta, diagnostics[:count], strict=True):
        np.testing.assert_equal(mask.sum(), row['common_post_push_steps'])
        if mask.any():
            np.testing.assert_allclose(np.sqrt(np.mean(change[mask]**2)), row['feedback_change_rms_rad'])
    # A control tick is 0.05 s. The applied pulse ends just before tick 204.
    window = slice(204, 224)
    active_window = np.logical_and.reduce([trace['alive'][:, window] for trace in (nominal, pushed, fixed)]).all(axis=1)
    nominal_xy = nominal['qpos'][:, window, 17:19].astype(float)
    pushed_xy = np.stack([trace['qpos'][:, window, 17:19] for trace in (pushed, fixed)])
    peak_mm = np.linalg.norm(pushed_xy-nominal_xy, axis=-1).max(axis=-1).T*1000
    return count, peak_mm[active_window].tolist()


def audit_feedback(directory, job, rows, feedback):
    indexed = {row['seed']: row for row in feedback}
    episodes = {mode: {row['seed']: row for row in cases} for mode, cases in rows.items()}
    checked, previews = 0, 0
    preview_displacement = []
    for path in sorted((directory/'jobs').glob(f"mechanism_{job['budget']}_*.json")):
        spec = read(path)
        first = spec['eval_start']
        if first not in indexed:
            continue
        seeds = list(range(first, first + spec['eval_count']))
        block_episodes = {mode: [cases[seed] for seed in seeds] for mode, cases in episodes.items()}
        block_previews, displacement = audit_feedback_block(directory/path.stem, seeds, block_episodes,
                                                            [indexed[seed] for seed in seeds], job['push_force'])
        if first == job['eval_start'] and not block_previews:
            raise ValueError(f'Missing first block counterfactual trajectories: {directory/path.stem}')
        previews += block_previews
        preview_displacement.extend(displacement)
        checked += len(seeds)
    if checked != len(feedback):
        raise ValueError(f'Unexpected counterfactual audit coverage: {directory}')
    evidence = dict(checked_recorded_action_cases=checked, checked_saved_cases=previews)
    if preview_displacement:
        closed, replay = np.asarray(preview_displacement).T
        evidence['preview_peak_xy_deviation_vs_nominal_within_one_sec_mm'] = dict(
            cases=len(closed), closed_median=float(np.median(closed)), replay_median=float(np.median(replay)),
            paired_closed_minus_replay_median=float(np.median(closed-replay)))
    return evidence


def compare_archived_qpos(job, observed):
    mode = 'nominal_closed' if job.get('paired_replay') else 'evaluation'
    path = ROOT/job['output']/mode/'initial_states.npz'
    if not observed or not path.is_file():
        return dict(compared_cases=0, missing_archived_cases=len(observed))
    seeds = list(range(job['eval_start'], job['eval_start']+job['eval_count']))
    with np.load(path, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays['seeds'], seeds)
        archive = dict(zip(seeds, arrays['qpos'], strict=True))
    expected = np.stack([archive[seed] for seed in observed])
    actual = np.stack(list(observed.values()))
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=0, err_msg=str(path))
    return dict(compared_cases=len(observed), missing_archived_cases=0,
                max_abs_delta=float(np.max(np.abs(actual-expected))), archive_sha256=digest(path))


def compare_archived_scores(job, replays, weight, repeat_training):
    """Describe a same-reset reproduction with separately trained weights."""
    location = ROOT/job['output']
    summary_file = location/'summary.json'
    if not summary_file.is_file():
        return None
    name = location.relative_to(S03).as_posix().replace('/', '__')
    job_file = S03/'jobs'/f'{name}.json'
    summary, config = (read(file) for file in (summary_file, location/'run_config.json'))
    job_hash = digest(job_file)
    checkpoint = ROOT/job['checkpoint']
    archived_training = checkpoint.parent/'run_config.json'
    if not archived_training.is_file():
        archived_training = checkpoint.parent.parent/'run_config.json'
    if (summary['status'] != 'completed' or summary['job_sha256'] != job_hash
            or config['job_sha256'] != job_hash or read(job_file) != job
            or config['checkpoint_sha256'] != digest(checkpoint)
            or config['training_config_sha256'] != digest(archived_training)):
        raise ValueError(f'Invalid historical score provenance: {location}')
    trained, repeated = read(archived_training), read(repeat_training)
    keys = ('model_sha256', 'reference_sha256', 'dataset_sha256') if job['method'] == 'guided' else (
        'model_sha256', 'reference_sha256')
    if any(trained[key] != repeated[key] for key in keys):
        raise ValueError(f'Historical and repeated inputs differ: {location}')
    modes = {}
    for mode, scores in replays.items():
        records = read(location/mode/'episodes.json')
        if any(not isinstance(row['clean_success30'], bool) for row in records):
            raise ValueError(f'Invalid historical clean scores: {location}/{mode}')
        old = {row['seed']: row['clean_success30'] for row in records}
        if (len(old) != len(records) or old.keys() != scores.keys()
                or not np.isclose(sum(old.values())/len(old), summary['summaries'][mode]['clean_success30'])):
            raise ValueError(f'Invalid case identities or summary in {location}/{mode}')
        modes[mode] = dict(archived_successes=sum(old.values()), repeated_successes=sum(scores.values()),
                           cases=len(old), archive_only=sum(old[case] and not scores[case] for case in old),
                           repeat_only=sum(scores[case] and not old[case] for case in old))
    archived_weight = config['checkpoint_sha256']
    return dict(archive_checkpoint_sha256=archived_weight, same_checkpoint=weight == archived_weight, modes=modes)


def contrast_scores(mapped, control, mapped_outcomes, control_outcomes):
    counts = paired(mapped, control)
    return dict(counts,
                gained_by_comparator_outcome=dict(Counter(
                    control_outcomes[case] for case in mapped if mapped[case] and not control[case])),
                lost_by_recovery_outcome=dict(Counter(
                    mapped_outcomes[case] for case in mapped if control[case] and not mapped[case])))


def pulse_flags(rows):
    if any(not isinstance(row[key], bool) for row in rows for key in PULSE_FLAGS):
        raise ValueError('Invalid S03 push validity flags')
    return {row['seed']: tuple(row[key] for key in PULSE_FLAGS) for row in rows}


def grasp_phases(rows):
    result = {}
    for row in rows:
        if row['clean_success30']:
            phase = 'strict_success'
        elif row['longest_hold_sec'] >= 30.:
            phase = 'held_30s_failed_strict'
        elif row['acquisition_sec'] is not None:
            phase = 'acquired_under_30s'
        else:
            phase = 'never_acquired'
        result[row['seed']] = phase
    return result


def phase_transition(source, destination):
    if source.keys() != destination.keys():
        raise ValueError('S03 phase comparison requires the same initial cases')
    transitions = Counter((previous, destination[case]) for case, previous in source.items())
    return {row: {column: transitions[row, column] for column in GRASP_PHASES} for row in GRASP_PHASES}


def compare_single_push(panels, flags, condition_resets):
    """Measure the effect of the registered pulse against the same unpushed start."""
    for (condition, budget, arm), pushed in flags.items():
        if condition != 'B5_push':
            continue
        nominal = flags.get(('B0_nominal', budget, arm))
        if nominal is None:
            continue
        baseline = panels[f'B0_nominal/{budget}']['arms'][arm]
        panel = panels[f'B5_push/{budget}']
        if (nominal.keys() != pushed.keys()
                or any(condition_resets['B0_nominal'][case] != condition_resets['B5_push'][case] for case in pushed)
                or baseline['weight_sha256'] != panel['arms'][arm]['weight_sha256']):
            raise ValueError(f'S03 pulse controls differ in resets or weights for {arm}/{budget}')
        common = [case for case, row in pushed.items() if row[0] and nominal[case][0]]
        post_nominal = {case: nominal[case][1] for case in common}
        post_pushed = {case: pushed[case][1] for case in common}
        end_nominal = {case: row[2] for case, row in nominal.items()}
        end_pushed = {case: row[2] for case, row in pushed.items()}
        panel.setdefault('single_push_vs_nominal', {})[arm] = dict(
            valid_before_pulse=dict(nominal=sum(row[0] for row in nominal.values()),
                                    pushed=sum(row[0] for row in pushed.values()),
                                    common=len(common),
                                    discordant=sum(row[0] != nominal[case][0] for case, row in pushed.items())),
            valid_one_second_after_given_common_valid=dict(nominal=sum(post_nominal.values()),
                pushed=sum(post_pushed.values()), cases=len(common),
                paired_change=paired(post_pushed, post_nominal) if common else None),
            strict_success30=dict(nominal=sum(end_nominal.values()), pushed=sum(end_pushed.values()),
                                  paired_change=paired(end_pushed, end_nominal)))


def pooled_single_push(audited):
    """Compare all four trained methods on the same cohort at both online budgets."""
    keys = [f'B5_push/{budget}' for budget in ONLINE_BUDGETS]
    cohort = {}
    signatures = []
    for seed, (panels, _, resets) in audited.items():
        pairs = [panels.get(key, {}).get('single_push_vs_nominal', {}) for key in keys]
        if all(all(arm in panel for arm in LEARNED_ARMS) for panel in pairs):
            cohort[seed] = pairs
            signatures.append(tuple(sorted(resets['B5_push'].items())))
    exact = bool(signatures) and all(signature == signatures[0] for signature in signatures)
    result = dict(training_seeds=list(cohort), exact_common_initial_qpos=exact, by_budget={})
    if exact:
        for index, budget in enumerate(ONLINE_BUDGETS):
            by_arm = {}
            for arm in LEARNED_ARMS:
                rows = [pairs[index][arm] for pairs in cohort.values()]
                after = [row['valid_one_second_after_given_common_valid'] for row in rows]
                strict = [row['strict_success30'] for row in rows]
                by_arm[arm] = dict(
                    one_second_after_given_common_valid={
                        key: sum(row[key] for row in after) for key in ('cases', 'nominal', 'pushed')},
                    strict_success30={key: sum(row[key] for row in strict) for key in ('nominal', 'pushed')})
            result['by_budget'][budget] = by_arm
    return result


def scenario_change(nominal, disturbed):
    return {case: int(outcome)-int(nominal[case]) for case, outcome in disturbed.items()}


def summarize_pose_displacement(condition, nominal, disturbed, cases, scores):
    """Describe success by measured displacement from each paired nominal reset."""
    if condition == 'B1_position':
        dx_dy = disturbed[:, 17:19]-nominal[:, 17:19]
        distance = np.linalg.norm(dx_dy, axis=1)*1000
        edges, unit = (0, 2, 4, 6), 'mm'
    else:
        q, p = nominal[:, 20:].astype(float), disturbed[:, 20:].astype(float)
        # The world-frame relative quaternion is p times the conjugate of q.
        w = np.sum(p*q, axis=1)
        axis = q[:, :1]*p[:, 1:] - p[:, :1]*q[:, 1:] - np.cross(p[:, 1:], q[:, 1:])
        np.testing.assert_allclose(axis[:, :2], 0., atol=1e-6, err_msg='The pose change must be world-Z yaw')
        distance = np.degrees(2*np.arctan2(axis[:, 2], w))
        edges, unit = (-10, -5, 0, 5, 10), 'degrees'
    if np.any(distance < edges[0]-1e-3) or np.any(distance > edges[-1]+1e-3):
        raise ValueError(f'Unexpected {condition} displacement outside the archived range')
    bands = np.searchsorted(edges[1:-1], distance, side='right')
    bins = []
    for index, bounds in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        subset = [case for case, band in zip(cases, bands, strict=True) if band == index]
        bins.append(dict(range=list(bounds), cases=len(subset), case_seeds=subset, by_arm={
            arm: dict(nominal_successes=sum(before[case] for case in subset),
                      disturbed_successes=sum(after[case] for case in subset))
            for arm, (before, after) in scores.items()}))
    result = dict(unit=unit, bins=bins)
    if condition == 'B1_position':
        positive_x, positive_y = (dx_dy >= 0.).T
        quadrants = []
        for x_sign, y_sign in (('-', '-'), ('-', '+'), ('+', '-'), ('+', '+')):
            mask = (positive_x == (x_sign == '+')) & (positive_y == (y_sign == '+'))
            subset = [case for case, selected in zip(cases, mask, strict=True) if selected]
            quadrants.append(dict(x_sign=x_sign, y_sign=y_sign, case_seeds=subset))
        result['world_xy_quadrants'] = quadrants
    return result


def compare_nominal_to_disturbance(panels, comparisons, cube_resets, outcomes):
    """Subtract each policy's nominal performance on the paired registered cases."""
    for budget in (0, *ONLINE_BUDGETS):
        nominal_key = f'B0_nominal/{budget}'
        nominal = comparisons.get(nominal_key, {})
        arms = LEARNED_ARMS if budget else ZERO_ARMS.values()
        r1 = 'recovery_R1' if budget else ZERO_ARMS['recovery_R1']
        for condition, allowed_changes in DISTURBANCE_RESET_QPOS.items():
            key = f'{condition}/{budget}'
            disturbed = comparisons.get(key, {})
            shared_arms = [arm for arm in arms if arm in nominal and arm in disturbed]
            if not shared_arms:
                continue
            cases = tuple(sorted(nominal[shared_arms[0]]['evaluation']))
            original_qpos = np.stack([cube_resets['B0_nominal'][case] for case in cases])
            disturbed_qpos = np.stack([cube_resets[condition][case] for case in cases])
            frozen_dims = np.ones(24, dtype=bool)
            frozen_dims[list(allowed_changes)] = False
            np.testing.assert_equal(original_qpos.shape, (len(cases), len(frozen_dims)))
            np.testing.assert_array_equal(original_qpos[:, frozen_dims], disturbed_qpos[:, frozen_dims],
                                          err_msg=f'Unexpected change to reset in {key}')
            by_arm, changes = {}, {}
            for arm in shared_arms:
                before, after = nominal[arm]['evaluation'], disturbed[arm]['evaluation']
                a, b = (panels[k]['arms'][arm]['weight_sha256'] for k in (nominal_key, key))
                if before.keys() != after.keys() or set(cases) != before.keys() or a != b:
                    raise ValueError(f'S03 disturbance does not isolate the setting for {arm}/{key}')
                change = contrast_scores(after, before, outcomes[key, arm]['evaluation'],
                                         outcomes[nominal_key, arm]['evaluation'])
                change['gained_from_nominal_outcome'] = change.pop('gained_by_comparator_outcome')
                change['lost_to_disturbed_outcome'] = change.pop('lost_by_recovery_outcome')
                by_arm[arm] = dict(nominal_successes=sum(before.values()), disturbed_successes=sum(after.values()),
                                   disturbed_minus_nominal=change)
                changes[arm] = scenario_change(before, after)
            by_comparator = {arm: paired(changes[r1], changes[arm])
                             for arm in shared_arms if arm != r1 and r1 in changes}
            comparison = dict(allowed_reset_changes=list(allowed_changes), by_arm=by_arm,
                              r1_minus_comparator_change=by_comparator)
            if allowed_changes:
                scores = {arm: (nominal[arm]['evaluation'], disturbed[arm]['evaluation']) for arm in shared_arms}
                comparison['pose_displacement'] = summarize_pose_displacement(
                    condition, original_qpos, disturbed_qpos, cases, scores)
            panels[key]['vs_nominal'] = comparison


def compare_budgets(panels, comparisons, outcomes, shape_phases):
    for key, panel in panels.items():
        condition, budget = key.split('/')
        if condition == 'mechanism' or budget == '0':
            continue
        lower_steps = ('0', '163840') if budget == '655360' else ('0',)
        for step in lower_steps:
            previous_key = f'{condition}/{step}'
            for arm, evaluations in comparisons[key].items():
                previous_arm = ZERO_ARMS.get(arm) if step == '0' else arm
                previous = comparisons.get(previous_key, {}).get(previous_arm)
                if previous is None:
                    continue
                after, before = (row['evaluation'] for row in (evaluations, previous))
                changes = contrast_scores(after, before, outcomes[key, arm]['evaluation'],
                                          outcomes[previous_key, previous_arm]['evaluation'])
                changes['gained_by_earlier_outcome'] = changes.pop('gained_by_comparator_outcome')
                changes['lost_by_later_outcome'] = changes.pop('lost_by_recovery_outcome')
                if (key, arm) in shape_phases:
                    changes['shape_phase_transition'] = phase_transition(
                        shape_phases[previous_key, previous_arm], shape_phases[key, arm])
                panel.setdefault('changes_from_lower_budget', {}).setdefault(arm, {})[step] = changes


def check_seed(root, seed, jobs, protocol_hash, *, shape_metrics=None):
    panels, evidence, condition_resets, outcomes, flags = {}, {}, {}, {}, {}
    shape_phases, cube_resets = {}, {}
    for arm, directory, budget, conditions, extra in s03_runs(jobs, seed):
        group = extra[1] if extra else ARMS[arm]
        label = f'{arm}_zero' if group == 'zero' else 'bc' if group == 'bc' else arm
        for condition in conditions:
            job = jobs[group, seed, condition, budget]
            rows, qpos, feedback = {}, {}, []
            scores, resets, weight = read_arm(root/directory, job, protocol_hash, run=root/arm, contact_rows=rows,
                                               initial_qpos=qpos, feedback_rows=feedback)
            anchor = condition_resets.setdefault(condition, {})
            if any(anchor.setdefault(case, fingerprint) != fingerprint for case, fingerprint in resets.items()):
                raise ValueError(f'Different paired initial qpos at {seed}/{condition}/{budget}: {label}')
            if condition == 'B0_nominal' or condition in DISTURBANCE_RESET_QPOS:
                cube_resets.setdefault(condition, {}).update(qpos)
            key = f'{condition}/{budget}'
            panel = panels.setdefault(key, dict(arms={}, contrasts={}, feedback_gain={}))
            evidence.setdefault(key, {})[label] = scores
            count = job['eval_count']
            panel['arms'][label] = dict(expected_cases=count, committed_cases=len(resets),
                                       complete=len(resets) == count, weight_sha256=weight,
                                       archived_initial_qpos=compare_archived_qpos(job, qpos),
                                       successes={mode: sum(values.values()) for mode, values in scores.items()})
            if feedback:
                action_change = feedback_action_summary(feedback, job['push_force'])
                action_change['evidence'] = audit_feedback(root/directory, job, rows, feedback)
                panel['arms'][label]['feedback_action_change'] = action_change
                panel['arms'][label]['feedback_continuous_change'] = feedback_continuous_change(rows)
            if len(resets) == count:
                outcome_by_mode = {mode: dict(zip((case['seed'] for case in cases), episode_outcomes(cases),
                                                  strict=True)) for mode, cases in rows.items()}
                outcomes[key, label] = outcome_by_mode
                panel['arms'][label]['contact_quality'] = {
                    mode: contact_quality(cases, outcome_by_mode[mode]) for mode, cases in rows.items()}
                if condition in ('B0_nominal', 'B5_push'):
                    flags[condition, budget, label] = pulse_flags(rows['evaluation'])
                if job.get('shape'):
                    episodes = rows['evaluation']
                    shape_phases[key, label] = grasp_phases(episodes)
                    if shape_metrics is not None:
                        shape_metrics.setdefault(key, {})[label] = dict(
                            acquired={case['seed']: case['acquisition_sec'] is not None for case in episodes},
                            held_at_least_30s={case['seed']: case['longest_hold_sec'] >= 30. for case in episodes})
                entry = panel['arms'][label]
                if label in ('original', 'guided', 'pure') and entry['archived_initial_qpos']['compared_cases'] == count:
                    archive_scores = compare_archived_scores(job, scores, weight, root/arm/'run_config.json')
                    if archive_scores is not None:
                        entry['archived_score_comparison'] = archive_scores
    comparisons = {}
    for key, panel in panels.items():
        complete = {arm: evidence[key][arm] for arm, row in panel['arms'].items() if row['complete']}
        comparisons[key] = complete
        for mapped in ('recovery_R1', 'recovery_R1_zero'):
            if mapped not in complete:
                continue
            for arm, control in complete.items():
                if arm == mapped:
                    continue
                if any(complete[mapped][mode].keys() != values.keys() for mode, values in control.items()):
                    raise ValueError(f'Completed panels use different reset lists: {seed}/{key}')
                contrast = {}
                for mode, comparator in control.items():
                    recovery = complete[mapped][mode]
                    contrast[mode] = contrast_scores(recovery, comparator, outcomes[key, mapped][mode],
                                                     outcomes[key, arm][mode])
                    if (key, mapped) in shape_phases:
                        contrast[mode]['shape_phase_transition'] = phase_transition(
                            shape_phases[key, arm], shape_phases[key, mapped])
                panel['contrasts'][arm] = contrast
        for arm, scores in complete.items():
            if 'nominal_replay' in scores:
                panel['feedback_gain'][arm] = {context: paired(scores[f'{context}_closed'],
                    scores[f'{context}_replay']) for context in ('nominal', 'pushed')}
    compare_budgets(panels, comparisons, outcomes, shape_phases)
    compare_single_push(panels, flags, condition_resets)
    compare_nominal_to_disturbance(panels, comparisons, cube_resets, outcomes)
    return panels, comparisons, condition_resets


def crossed_comparisons(audited):
    groups = defaultdict(list)
    for seed, (_, panels, scene_resets) in audited.items():
        for panel, arms in panels.items():
            if 'recovery_R1' not in arms:
                continue
            condition, _ = panel.split('/')
            for control in ('original', 'guided', 'pure'):
                if control not in arms:
                    continue
                for mode, base in arms[control].items():
                    recovery = arms['recovery_R1'][mode]
                    cases = tuple(sorted(base))
                    resets = tuple(scene_resets[condition][case] for case in cases)
                    groups[panel, control, mode].append(dict(
                        seed=seed, cases=cases, resets=resets,
                        successes=dict(recovery=sum(recovery.values()), comparator=sum(base.values())),
                        differences=[int(recovery[case])-int(base[case]) for case in cases]))
    result = {}
    for (panel, control, mode), rows in groups.items():
        if len(rows) < 2:
            continue
        seeds = [row['seed'] for row in rows]
        counts = {row['seed']: row['successes'] for row in rows}
        first = rows[0]
        paired_resets = all(row['cases'] == first['cases'] and row['resets'] == first['resets'] for row in rows)
        comparison = dict(training_seeds=seeds, successes_by_seed=counts, exact_common_initial_qpos=paired_resets)
        if paired_resets:
            delta = np.asarray([row['differences'] for row in rows])
            comparison.update(cases_per_training_seed=delta.shape[1], difference=float(delta.mean()),
                              crossed_bootstrap_95=bootstrap_interval(delta),
                              seed_test_p=sign_flip_pvalue(delta.mean(axis=1)) if len(rows) == len(audited) else None)
        result.setdefault(panel, {}).setdefault(control, {})[mode] = comparison
    return result


def crossed_budget_gains(audited):
    """Compare gains after subtracting each method's earlier score on each paired start."""
    groups = defaultdict(list)
    for seed, (_, panels, scene_resets) in audited.items():
        for condition, resets in scene_resets.items():
            if condition == 'mechanism':
                continue
            for start, stop in ((0, 163840), (0, 655360), (163840, 655360)):
                earlier = panels.get(f'{condition}/{start}', {})
                later = panels.get(f'{condition}/{stop}', {})
                for control in ('original', 'guided', 'pure'):
                    last_arms = ('recovery_R1', control)
                    first_arms = tuple(ZERO_ARMS.get(arm) for arm in last_arms) if start == 0 else last_arms
                    if not (set(first_arms) <= earlier.keys() and set(last_arms) <= later.keys()):
                        continue
                    values = [earlier[arm]['evaluation'] for arm in first_arms]
                    values.extend(later[arm]['evaluation'] for arm in last_arms)
                    cases = tuple(sorted(values[0]))
                    if any(values[0].keys() != row.keys() for row in values[1:]):
                        raise ValueError(f'Mismatched budgets for {seed}/{condition}/{control}')
                    before_r1, before_control, after_r1, after_control = np.asarray(
                        [[int(row[case]) for case in cases] for row in values])
                    contrast = (after_r1-before_r1) - (after_control-before_control)
                    counts = dict(recovery_initial=int(before_r1.sum()), comparator_initial=int(before_control.sum()),
                                  recovery_final=int(after_r1.sum()), comparator_final=int(after_control.sum()),
                                  gain_difference=float(contrast.mean()))
                    signature = tuple((case, resets[case]) for case in cases)
                    groups[condition, start, stop, control].append((seed, signature, counts, contrast))
    result = {}
    for (condition, start, stop, control), rows in groups.items():
        exact = all(signature == rows[0][1] for _, signature, _, _ in rows)
        comparison = dict(training_seeds=[row[0] for row in rows], exact_common_initial_qpos=exact,
                          by_seed={seed: counts for seed, _, counts, _ in rows})
        if exact:
            delta = np.stack([row[3] for row in rows])
            comparison.update(cases_per_training_seed=delta.shape[1], difference=float(delta.mean()),
                              crossed_bootstrap_95=bootstrap_interval(delta))
        result.setdefault(condition, {}).setdefault(f'{start}/{stop}', {})[control] = comparison
    return result


def crossed_within_arm_budget_changes(audited):
    """Summarize training changes relative to each arm's own earlier checkpoint."""
    groups = defaultdict(list)
    for seed, (details, panels, scene_resets) in audited.items():
        for key, panel in details.items():
            condition, stop = key.split('/')
            for arm, checkpoints in panel.get('changes_from_lower_budget', {}).items():
                after = panels[key][arm]['evaluation']
                cases = tuple(sorted(after))
                signature = tuple((case, scene_resets[condition][case]) for case in cases)
                for start, changes in checkpoints.items():
                    earlier_arm = ZERO_ARMS[arm] if start == '0' else arm
                    before = panels[f'{condition}/{start}'][earlier_arm]['evaluation']
                    delta = scenario_change(before, after)
                    groups[condition, f'{start}/{stop}', arm].append(
                        (seed, signature, sum(before.values()), sum(after.values()), changes,
                         [delta[case] for case in cases]))
    result = {}
    for (condition, interval, arm), rows in groups.items():
        if len(rows) < 2:
            continue
        exact = all(row[1] == rows[0][1] for row in rows)
        entry = dict(training_seeds=[row[0] for row in rows], exact_common_initial_qpos=exact)
        if exact:
            values = np.asarray([row[5] for row in rows])
            improved, regressed = Counter(), Counter()
            for row in rows:
                improved.update(row[4]['gained_by_earlier_outcome'])
                regressed.update(row[4]['lost_by_later_outcome'])
            entry.update(paired_cases=values.size, before=sum(row[2] for row in rows), after=sum(row[3] for row in rows),
                         gained=int((values > 0).sum()), lost=int((values < 0).sum()), net_difference=float(values.mean()),
                         crossed_bootstrap_95=bootstrap_interval(values),
                         gained_by_earlier_outcome=dict(improved), lost_by_later_outcome=dict(regressed))
        result.setdefault(condition, {}).setdefault(interval, {})[arm] = entry
    return result


def crossed_disturbance_changes(audited):
    """Pool R1's relative disturbance effect when both reset panels agree across seeds."""
    groups = defaultdict(list)
    for seed, (details, panels, scene_resets) in audited.items():
        for key, panel in details.items():
            controls = panel.get('vs_nominal', {}).get('r1_minus_comparator_change', {})
            if not controls:
                continue
            condition, budget = key.split('/')
            nominal, disturbed = panels[f'B0_nominal/{budget}'], panels[key]
            label = ZERO_ARMS['recovery_R1'] if budget == '0' else 'recovery_R1'
            r1 = scenario_change(nominal[label]['evaluation'], disturbed[label]['evaluation'])
            cases = tuple(sorted(r1))
            signature = tuple((case, scene_resets['B0_nominal'][case], scene_resets[condition][case]) for case in cases)
            for control in controls:
                changes = scenario_change(nominal[control]['evaluation'], disturbed[control]['evaluation'])
                delta = [r1[case]-changes[case] for case in cases]
                groups[key, control].append((seed, signature, delta))
    result, budget_changes = {}, {}
    for (key, control), rows in groups.items():
        if len(rows) < 2:
            continue
        exact = all(signature == rows[0][1] for _, signature, _ in rows)
        comparison = dict(training_seeds=[seed for seed, _, _ in rows], exact_common_initial_qpos=exact)
        if exact:
            values = np.asarray([delta for _, _, delta in rows])
            comparison.update(difference=float(values.mean()), cases_per_training_seed=values.shape[1],
                              crossed_bootstrap_95=bootstrap_interval(values))
            pose = audited[rows[0][0]][0][key]['vs_nominal'].get('pose_displacement')
            if pose:
                columns = {case: index for index, (case, _, _) in enumerate(rows[0][1])}
                comparison['pose_displacement'] = crossed_pose_displacement(pose, columns, values)
        result.setdefault(key, {})[control] = comparison
    earlier, later = ONLINE_BUDGETS
    for (key, control), rows in groups.items():
        condition, budget = key.split('/')
        if int(budget) != earlier:
            continue
        before = {seed: (signature, delta) for seed, signature, delta in rows}
        after = {seed: (signature, delta) for seed, signature, delta in
                 groups.get((f'{condition}/{later}', control), ())}
        seeds = sorted(before.keys() & after.keys())
        if len(seeds) < 2:
            continue
        anchor = before[seeds[0]][0]
        exact = all(before[seed][0] == after[seed][0] == anchor for seed in seeds)
        comparison = dict(training_seeds=seeds, online_budgets=list(ONLINE_BUDGETS),
                          exact_common_initial_qpos=exact)
        if exact:
            start, end = (np.asarray([arm[seed][1] for seed in seeds]) for arm in (before, after))
            delta = end-start
            comparison.update(cases_per_training_seed=delta.shape[1], earlier_difference=float(start.mean()),
                              later_difference=float(end.mean()), difference=float(delta.mean()),
                              crossed_bootstrap_95=bootstrap_interval(delta))
            pose = audited[seeds[0]][0][key]['vs_nominal'].get('pose_displacement')
            if pose:
                columns = {case: index for index, (case, _, _) in enumerate(anchor)}
                breakdown = crossed_pose_displacement(pose, columns, delta, earlier=start, later=end)
                comparison['pose_displacement'] = breakdown
                if 'world_xy_quadrants' in breakdown:
                    comparison['world_xy_quadrants'] = breakdown['world_xy_quadrants']
        budget_changes.setdefault(condition, {})[control] = comparison
    return result, budget_changes


def crossed_pose_groups(groups, columns, values, **other_budgets):
    result = []
    for group in groups:
        cases = group['case_seeds']
        if cases:
            indices = [columns[case] for case in cases]
            selected = values[:, indices]
            labels = {name: group[name] for name in ('range', 'x_sign', 'y_sign') if name in group}
            other = {f'{name}_difference': float(data[:, indices].mean()) for name, data in other_budgets.items()}
            result.append(dict(labels, cases_per_training_seed=len(cases), difference=float(selected.mean()),
                               crossed_bootstrap_95=bootstrap_interval(selected), **other))
    return result


def crossed_pose_displacement(pose, columns, values, **other_budgets):
    breakdown = dict(unit=pose['unit'], bins=crossed_pose_groups(pose['bins'], columns, values, **other_budgets))
    if 'world_xy_quadrants' in pose:
        breakdown['world_xy_quadrants'] = crossed_pose_groups(pose['world_xy_quadrants'], columns, values,
                                                              **other_budgets)
    if pose['unit'] == 'degrees':
        contrast = yaw_direction_contrast(pose['bins'], columns, values, **other_budgets)
        if contrast is not None:
            breakdown['large_yaw_negative_minus_positive'] = contrast
    return breakdown


def yaw_direction_contrast(bins, columns, values, **other_budgets):
    """Contrast the outer yaw bins, sharing seed weights across both sets of initial poses."""
    bands = ([-10, -5], [5, 10])
    by_band = {entry['range'][0]: entry['case_seeds'] for entry in bins if entry['range'] in bands}
    indices = [[columns[case] for case in by_band.get(band[0], [])] for band in bands]
    if not all(indices):
        return None
    rng = np.random.default_rng(711)
    draws = 5000
    n = values.shape[0]
    seed_weights = rng.multinomial(n, np.full(n, 1/n), size=draws)/n
    samples = []
    for columns_in_band in indices:
        count = len(columns_in_band)
        case_weights = rng.multinomial(count, np.full(count, 1/count), size=draws)/count
        samples.append(np.sum((seed_weights @ values[:, columns_in_band])*case_weights, axis=1))

    def difference(data):
        return float(data[:, indices[0]].mean()-data[:, indices[1]].mean())

    other = {f'{name}_difference': difference(data) for name, data in other_budgets.items()}
    return dict(ranges=bands, cases_per_training_seed=list(map(len, indices)), difference=difference(values),
                crossed_bootstrap_95=np.quantile(samples[0]-samples[1], [.025, .975]).tolist(), **other)


def feedback_deltas(scores, cases):
    outcomes = {mode: np.asarray([int(values[case]) for case in cases]) for mode, values in scores.items()}
    nominal = outcomes['nominal_closed'] - outcomes['nominal_replay']
    pushed = outcomes['pushed_closed'] - outcomes['pushed_replay']
    return dict(nominal=nominal, pushed=pushed, push_specific=pushed-nominal)


def crossed_feedback_gains(audited):
    """Compare the change due to live feedback in the two matched learned arms."""
    key = f'mechanism/{ONLINE_BUDGETS[-1]}'
    by_seed, signatures, forces, differences = {}, [], set(), defaultdict(list)
    for seed, (details, panels, resets) in audited.items():
        pair = panels.get(key, {})
        if not {'original', 'recovery_R1'} <= pair.keys():
            continue
        r1, original = (pair[arm] for arm in ('recovery_R1', 'original'))
        initial_cases = original['nominal_closed'].keys()
        if any(scores.keys() != initial_cases for modes in (r1, original) for scores in modes.values()):
            raise ValueError(f'Incompatible feedback trials at training seed {seed}')
        cases = tuple(sorted(initial_cases))
        signatures.append(tuple((case, resets['mechanism'][case]) for case in cases))
        arms = details[key]['arms']
        forces.update(arms[arm]['feedback_action_change']['push_force_n'] for arm in ('recovery_R1', 'original'))
        r1_gains, original_gains = (feedback_deltas(scores, cases) for scores in (r1, original))
        comparisons = {}
        for context, gain in r1_gains.items():
            original_gain = original_gains[context]
            diff = gain-original_gain
            differences[context].append(diff)
            comparisons[context] = dict(recovery_gain=float(gain.mean()), original_gain=float(original_gain.mean()),
                                        difference=float(diff.mean()))
        by_seed[seed] = dict(cases=len(cases), comparisons=comparisons)
    if not by_seed:
        return dict(training_seeds=[], by_seed={})
    force, = forces
    exact = all(signature == signatures[0] for signature in signatures)
    result = dict(training_seeds=list(by_seed), by_seed=by_seed, push_force_n=force, exact_common_initial_qpos=exact)
    if exact and len(by_seed) >= 2:
        result['pooled'] = {}
        for context, changes in differences.items():
            delta = np.stack(changes)
            result['pooled'][context] = dict(difference=float(delta.mean()), crossed_bootstrap_95=bootstrap_interval(delta))
    return result


def summarize_convergence(points, budgets):
    missing = [budget for budget in budgets if budget not in points]
    if missing:
        return dict(missing_budgets=missing)
    rates = [points[budget]['successes']/points[budget]['cases'] for budget in budgets]
    passing = [rate >= THRESHOLD for rate in rates]
    first = next((budget for budget, passed in zip(budgets, passing, strict=True) if passed), None)
    confirmation = next((index for index in range(1, len(budgets))
                         if passing[index-1] and passing[index]), None)
    return dict(missing_budgets=[], first_measured_threshold_step=first,
                sustained_onset_step=budgets[confirmation-1] if confirmation is not None else None,
                confirmation_step=budgets[confirmation] if confirmation is not None else None,
                fell_below_after_first_threshold=any(not passed and first is not None and budget > first
                                                     for budget, passed in zip(budgets, passing, strict=True)))


def matched_online_confirmation(by_seed):
    """Compare threshold confirmations only where both online grids were measured."""
    labels = {(True, True): 'both', (True, False): 'recovery_only',
              (False, True): 'comparator_only', (False, False): 'neither'}
    comparisons = {}
    for arm in LEARNED_ARMS[1:]:
        groups = {name: [] for name in labels.values()}
        for seed, arms in by_seed.items():
            if 'recovery_R1' not in arms or arm not in arms:
                continue
            recovery, control = arms['recovery_R1']['online'], arms[arm]['online']
            if recovery['missing_budgets'] or control['missing_budgets']:
                continue
            outcome = (recovery['confirmation_step'] is not None, control['confirmation_step'] is not None)
            groups[labels[outcome]].append(seed)
        comparisons[arm] = dict(eligible_training_seeds=sum(map(len, groups.values())),
                                seed_ids_by_confirmation=groups)
    return comparisons


def four_arm_contact_sensitivity(studies):
    """Aggregate contact-tolerance counts on the common completed four-arm cohort."""
    results = {}
    for condition in CONDITIONS[:-1]:
        for budget in ONLINE_BUDGETS:
            key = f'{condition}/{budget}'
            counts = {threshold: dict.fromkeys(LEARNED_ARMS, 0) for threshold in CONTACT_TOLERANCES_MM}
            seeds, cases = [], 0
            for seed, study in studies.items():
                arms = study.get(key, {}).get('arms', {})
                if not all(arms.get(arm, {}).get('complete') for arm in LEARNED_ARMS):
                    continue
                sizes = {arms[arm]['committed_cases'] for arm in LEARNED_ARMS}
                count, = sizes
                seeds.append(seed)
                cases += count
                for arm in LEARNED_ARMS:
                    for row in arms[arm]['contact_quality']['evaluation']['thresholds']:
                        counts[row['tolerance_mm']][arm] += round(row['success_rate']*count)
            if seeds:
                results[key] = dict(training_seeds=seeds, cases_per_arm=cases, strict_tolerance_mm=3,
                                    successes_by_tolerance_mm=counts)
    return results


def crossed_shape_phase_changes(studies):
    """Pool matched phase transitions across completed shape-transfer panels."""
    groups = defaultdict(list)
    for seed, panels in studies.items():
        for key, panel in panels.items():
            if not key.startswith(('X_cuboid/', 'X_sphere/')):
                continue
            for arm, modes in panel['contrasts'].items():
                transition = modes['evaluation']['shape_phase_transition']
                groups[key, 'comparator_to_r1', arm].append((seed, transition))
            for arm, checkpoints in panel.get('changes_from_lower_budget', {}).items():
                for step, changes in checkpoints.items():
                    groups[key, 'earlier_to_later', f'{arm}/{step}'].append((seed, changes['shape_phase_transition']))
    result = {}
    for (key, comparison, source), rows in groups.items():
        if len(rows) < 2:
            continue
        matrix = {before: {after: sum(table[before][after] for _, table in rows) for after in GRASP_PHASES}
                  for before in GRASP_PHASES}
        n = sum(sum(row.values()) for row in matrix.values())
        counts_before = {phase: sum(matrix[phase].values()) for phase in GRASP_PHASES}
        counts_after = {phase: sum(row[phase] for row in matrix.values()) for phase in GRASP_PHASES}
        result.setdefault(key, {}).setdefault(comparison, {})[source] = dict(
            training_seeds=[seed for seed, _ in rows], paired_cases=n, before=counts_before,
            after=counts_after, phase_transition=matrix)
    return result


def four_arm_shape_budget_changes(audited):
    """Compare both training budgets on the same fully replayed shape cohort."""
    result = {}
    short, long = ONLINE_BUDGETS
    for shape in ('X_cuboid', 'X_sphere'):
        keys = (f'{shape}/{short}', f'{shape}/{long}')
        cohort, signatures = {}, []
        for seed, (details, _, resets) in audited.items():
            if not all(details.get(key, {}).get('arms', {}).get(arm, {}).get('complete')
                       for key in keys for arm in LEARNED_ARMS):
                continue
            cohort[seed] = {key: details[key] for key in keys}
            signatures.append(tuple(sorted(resets[shape].items())))
        if len(cohort) < 2:
            continue
        changes = crossed_shape_phase_changes(cohort)[keys[1]]['earlier_to_later']
        result[shape] = dict(training_seeds=list(cohort), online_budgets=list(ONLINE_BUDGETS),
                             exact_common_initial_qpos=all(row == signatures[0] for row in signatures),
                             arms={arm: changes[f'{arm}/{short}'] for arm in LEARNED_ARMS})
    return result


def convergence_by_condition(audited):
    """Use complete independent panels at the exact recorded budgets."""
    conditions = {}
    for condition in CONDITIONS[:-1]:
        by_seed = {}
        for seed, (_, panels, _) in audited.items():
            arms = {}
            for arm in LEARNED_ARMS:
                zero_arm = ZERO_ARMS.get(arm)
                labels = {budget: arm for budget in ONLINE_BUDGETS}
                if zero_arm:
                    labels[0] = zero_arm
                scores = {budget: panels.get(f'{condition}/{budget}', {}).get(label, {}).get('evaluation')
                          for budget, label in sorted(labels.items())}
                completed = {budget: cases for budget, cases in scores.items() if cases is not None}
                if not completed:
                    continue
                trials = list(completed.values())
                if any(row.keys() != trials[0].keys() for row in trials[1:]):
                    raise ValueError(f'Different convergence resets for {seed}/{condition}/{arm}')
                points = {budget: dict(successes=sum(cases.values()), cases=len(cases))
                          for budget, cases in completed.items()}
                arm_summary = dict(checkpoints=points, online=summarize_convergence(points, ONLINE_BUDGETS))
                if zero_arm:
                    arm_summary['including_zero'] = summarize_convergence(points, (0, *ONLINE_BUDGETS))
                arms[arm] = arm_summary
            if arms:
                by_seed[seed] = arms
        conditions[condition] = by_seed
    return dict(threshold=THRESHOLD, online_budgets=ONLINE_BUDGETS, conditions=conditions,
                matched_online_confirmation={condition: matched_online_confirmation(seeds)
                                             for condition, seeds in conditions.items()})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=CUBE/'s03_verified_progress.json')
    args = parser.parse_args()
    training, jobs, spec = frozen()
    seeds = spec['training_seeds']
    equality = ppo_equivalence(training, jobs, seeds)
    protocol_hash = digest(S03/'evaluation_protocol.json')
    audited, shape_audits = {}, {}
    for seed in seeds:
        shape_metrics = {}
        panels, scores, resets = check_seed(CUBE/f's{seed}', seed, jobs, protocol_hash,
                                           shape_metrics=shape_metrics)
        audited[seed] = (panels, scores, resets)
        shape_audits[seed] = (panels, shape_metrics, resets)
    studies = {seed: value[0] for seed, value in audited.items()}
    rows = [arm for panels in studies.values() for panel in panels.values() for arm in panel['arms'].values()]
    covered = sum(row['complete'] for row in rows)
    contact_quality_modes = sum(len(row.get('contact_quality', {})) for row in rows)
    archived_resets = [row['archived_initial_qpos'] for row in rows]
    disturbance_comparisons, disturbance_budget_changes = crossed_disturbance_changes(audited)
    report = dict(complete=covered == len(rows), verified_panels=covered, expected_panels=len(rows),
                  committed_cases=sum(row['committed_cases'] for row in rows),
                  expected_cases=sum(row['expected_cases'] for row in rows),
                  committed_rollouts=sum(row['committed_cases']*len(row['successes']) for row in rows),
                  expected_rollouts=sum(row['expected_cases']*len(row['successes']) for row in rows),
                  archived_initial_qpos=dict(
                      compared_cases=sum(row['compared_cases'] for row in archived_resets),
                      missing_archived_cases=sum(row['missing_archived_cases'] for row in archived_resets),
                      max_abs_delta=max((row['max_abs_delta'] for row in archived_resets if row['compared_cases']),
                                        default=None)),
                  contact_quality_modes=contact_quality_modes, contact_tolerances_mm=CONTACT_TOLERANCES_MM,
                  evaluation_protocol_sha256=protocol_hash, same_archived_fixed_tuned_ppo_checkpoint=equality,
                  train_seeds=studies, crossed_training_seed_comparisons=crossed_comparisons(audited),
                  crossed_budget_gain_comparisons=crossed_budget_gains(audited),
                  crossed_within_arm_budget_changes=crossed_within_arm_budget_changes(audited),
                  crossed_disturbance_change_comparisons=disturbance_comparisons,
                  crossed_disturbance_budget_changes=disturbance_budget_changes,
                  pooled_single_push_controls=pooled_single_push(audited),
                  crossed_feedback_gain_comparisons=crossed_feedback_gains(audited),
                  four_arm_contact_sensitivity=four_arm_contact_sensitivity(studies),
                  crossed_shape_phase_changes=crossed_shape_phase_changes(studies),
                  four_arm_shape_budget_changes=four_arm_shape_budget_changes(audited),
                  crossed_shape_grasp_metrics=crossed_comparisons(shape_audits),
                  convergence=convergence_by_condition(audited))
    with NamedTemporaryFile(mode='w', dir=args.output.parent, prefix=f'.{args.output.name}.', delete=False) as stream:
        stream.write(json.dumps(report, indent=2)+'\n')
    Path(stream.name).replace(args.output)
    print(f'S03 independent replay panels: {covered}/{len(rows)}', flush=True)


if __name__ == '__main__':
    main()
