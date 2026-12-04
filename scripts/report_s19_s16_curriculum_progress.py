"""Audit completed independent S16 evaluations as checkpoint replays arrive."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from evaluate_s19_s16_curriculum import BATCH, METHODS, METRICS, SERIES, STEPS, native_run, source
from report_s19_cube import convergence, paired
from run_s19_guidance_history import digest, read, save
from run_s19_s16_curriculum import HISTORY, OUTPUT, ROOT, STUDY, rows_for


EVALUATOR = Path(__file__).with_name('evaluate_s19_s16_curriculum.py')
PHASE_STEPS = STEPS[-1]


def read_panel(path, run, step, condition, seeds, initial):
    data = read(path)
    binding = dict(checkpoint_sha256=digest(run/f'step_{step:09d}/params.pkl'),
                   run_config_sha256=digest(run/'run_config.json'), condition=condition,
                   seeds=seeds, backend='cpu', batch=BATCH, source_sha256=digest(EVALUATOR),
                   standard_open_reset=True)
    episodes = data['episodes']
    if (data['binding'] != binding or data['initial_qpos'] != initial
            or [row['seed'] for row in episodes] != seeds):
        raise ValueError(f'S16 replay inputs disagree at {path}')
    flags = ['success30', 'forbidden', 'final_valid']
    if condition == 'push960':
        flags += ['pre_event_valid', 'post_event_success', 'clean_sustained_post_event_success']
    if any(type(row[key]) is not bool for row in episodes for key in flags):
        raise ValueError(f'Non-boolean S16 outcomes at {path}')
    metric = METRICS[condition]
    scores = {row['seed']: int(row[metric]) for row in episodes}
    diagnostics = {key: sum(row[key] for row in episodes) for key in flags}
    diagnostics['ever_valid_pad_pair'] = sum(row['pad_pair_fraction'] > 0 for row in episodes)
    diagnostics['median_peak_force_n'] = float(np.median([row['peak_force_n'] for row in episodes]))
    if condition == 'push960':
        # S14's event_applied flag denotes the enabled condition. Use active control steps for reach.
        diagnostics['completed_push_window'] = sum(row['actual_control_steps'] >= 204 for row in episodes)
        if any(row[metric] and (not row['pre_event_valid'] or not row['post_event_success'] or row['forbidden'])
               for row in episodes):
            raise ValueError(f'Invalid recorded S16 push success at {path}')
    continuous_hold = {row['seed']: int(row['success30']) for row in episodes} if condition == 'push960' else None
    summary = dict(cases=len(scores), success=sum(scores.values()), diagnostics=diagnostics,
                   episodes_sha256=digest(path))
    return scores, summary, continuous_hold


def learning_keys(phases):
    return [(phase, step) for phase in phases for step in (STEPS if phase == 1 else STEPS[1:])]


def learning_curves(traces, phases_by_series, conditions=METRICS):
    curves = {}
    for arm in METHODS:
        for series, phases in phases_by_series.items():
            keys = learning_keys(phases)
            for condition in conditions:
                points = [traces.get((phase, condition, step), {}).get((arm, series)) for phase, step in keys]
                if any(point is None for point in points):
                    continue
                steps = np.asarray([(phase-1)*PHASE_STEPS+step for phase, step in keys])
                rates = np.asarray([sum(point.values())/len(point) for point in points])
                curves[f'{arm}/{series}/{condition}'] = dict(steps=steps.tolist(), rates=rates.tolist(),
                                                             **convergence(steps,rates,.75))
    return curves


def comparison_arms():
    for arm in METHODS:
        yield f'{arm}/curriculum_minus_open', (arm, 'curriculum'), (arm, 'open')
    for series in SERIES:
        yield f'{series}/r1_minus_original_reference', ('recovery', series), ('residual', series)
    yield 'r1_open_minus_ppo_curriculum', ('recovery', 'open'), ('ppo', 'curriculum')


def comparisons(values):
    result = {name: paired(values[left], values[right]) for name, left, right in comparison_arms()
              if left in values and right in values}
    keys = tuple((method, course) for method in ('recovery', 'residual') for course in ('curriculum', 'open'))
    if all(key in values for key in keys):
        a, b, c, d = (values[key] for key in keys)
        result['r1_by_curriculum_interaction'] = paired({s: a[s]-b[s] for s in a}, {s: c[s]-d[s] for s in c})
    return result


def matched_learning_curves(traces, phases_by_series, seeds, conditions=METRICS):
    """Compare only the common consecutive checkpoints from zero online steps."""
    matched = {}
    for name, left, right in comparison_arms():
        phases = phases_by_series[left[1]]
        for condition in conditions:
            steps, left_rows, right_rows = [], [], []
            for phase, step in learning_keys(phases):
                values = traces.get((phase, condition, step), {})
                if left not in values or right not in values:
                    break
                steps.append((phase-1)*PHASE_STEPS+step)
                left_rows.append([values[left][seed] for seed in seeds])
                right_rows.append([values[right][seed] for seed in seeds])
            if len(steps) < 2:
                continue
            left_scores, right_scores = np.asarray(left_rows), np.asarray(right_rows)
            left_rates, right_rates = left_scores.mean(axis=1), right_scores.mean(axis=1)
            left_auc = np.trapezoid(left_scores, steps, axis=0)/steps[-1]
            right_auc = np.trapezoid(right_scores, steps, axis=0)/steps[-1]
            matched[f'{name}/{condition}'] = dict(
                steps=steps, threshold=.75, interval_scope='paired held-out starts within one training seed',
                left=dict(arm='/'.join(left), rates=left_rates.tolist(),
                          **convergence(np.asarray(steps), left_rates, .75)),
                right=dict(arm='/'.join(right), rates=right_rates.tolist(),
                           **convergence(np.asarray(steps), right_rates, .75)),
                auc=paired(dict(zip(seeds, left_auc, strict=True)), dict(zip(seeds, right_auc, strict=True))),
                auc_above_start=paired(dict(zip(seeds, left_auc-left_scores[0], strict=True)),
                                       dict(zip(seeds, right_auc-right_scores[0], strict=True))))
    return matched


def curriculum_interaction_curves(traces, phases, seeds, conditions=METRICS):
    """Measure how much the course changes the R1 advantage over the original residual."""
    arms = tuple((method, series) for method in ('recovery', 'residual') for series in ('curriculum', 'open'))
    results = {}
    for condition in conditions:
        steps, recovery_rows, residual_rows = [], [], []
        for phase, step in learning_keys(phases):
            scores = traces.get((phase, condition, step), {})
            if not all(arm in scores for arm in arms):
                break
            recovery_curriculum, recovery_open, residual_curriculum, residual_open = (scores[arm] for arm in arms)
            recovery_rows.append([recovery_curriculum[seed]-recovery_open[seed] for seed in seeds])
            residual_rows.append([residual_curriculum[seed]-residual_open[seed] for seed in seeds])
            steps.append((phase-1)*PHASE_STEPS+step)
        if len(steps) < 2:
            continue
        recovery, residual = np.asarray(recovery_rows), np.asarray(residual_rows)
        recovery_auc = np.trapezoid(recovery, steps, axis=0)/steps[-1]
        residual_auc = np.trapezoid(residual, steps, axis=0)/steps[-1]
        metrics = dict(initial=(recovery[0], residual[0]), terminal=(recovery[-1], residual[-1]),
                       auc=(recovery_auc, residual_auc),
                       auc_above_start=(recovery_auc-recovery[0], residual_auc-residual[0]))
        results[condition] = dict(
            steps=steps, interval_scope='paired held-out starts within one training seed',
            recovery_curriculum_minus_open=recovery.mean(axis=1).tolist(),
            residual_curriculum_minus_open=residual.mean(axis=1).tolist(),
            interaction=(recovery-residual).mean(axis=1).tolist(),
            effects={metric: paired(dict(zip(seeds, left, strict=True)), dict(zip(seeds, right, strict=True)))
                     for metric, (left, right) in metrics.items()})
    return results


def jobs(plans):
    order = ('recovery', 'residual', 'ppo', 'historical')
    for phase in (1, 2, 3):
        for series, rows in plans.items():
            if len(rows) < phase or (series == 'approach-wide' and phase == 1):
                continue
            for arm in order:
                yield arm, series, phase, source(arm, rows[phase-1])


def shared_boundary(arm, series, phase, plans, seeds):
    if phase == 1:
        if series != 'open':
            return None
        previous_series, previous_phase, previous_step = 'curriculum', 1, 0
    else:
        previous_series = 'curriculum' if series == 'approach-wide' else series
        previous_phase, previous_step = phase-1, PHASE_STEPS
    old_run, old_config, _, _ = native_run(arm, previous_phase, plans[previous_series], seeds)
    new_run, new_config, _, _ = native_run(arm, phase, plans[series], seeds)
    old_weight = old_run/f'step_{previous_step:09d}/params.pkl'
    new_weight = new_run/'step_000000000/params.pkl'
    keys = ('model_sha256', 'reference_sha256', 'method', 'pad_shaping', 'height_weight', 'actor_dim', 'critic_dim')
    if (all(old_config[key] == new_config[key] for key in keys)
            and old_config['s15']['model_assets_sha256'] == new_config['s15']['model_assets_sha256']
            and digest(old_weight) == digest(new_weight)):
        return previous_series, previous_phase, previous_step, old_run
    return None


def replay_steps(arm, series, phase, plans, seeds, directory, conditions=METRICS):
    boundary = shared_boundary(arm, series, phase, plans, seeds)
    if boundary is None:
        return STEPS
    previous_series, previous_phase, previous_step, run = boundary
    paths = {condition: directory/arm/previous_series/f'p{previous_phase}'/condition/
            f'step_{previous_step:09d}'/'episodes.json' for condition in conditions}
    if not all(path.is_file() for path in paths.values()):
        return STEPS
    for condition, path in paths.items():
        initial = read(directory/f'{condition}_initial_qpos.json')
        read_panel(path, run, previous_step, condition, seeds, initial)
    return STEPS[1:]


def pending_checkpoints(arm, series, phase, plans, seeds, directory):
    run, _, _, _ = native_run(arm, phase, plans[series], seeds)
    stage = directory/arm/series/f'p{phase}'
    for condition in METRICS:
        pending = []
        for step in replay_steps(arm, series, phase, plans, seeds, directory, (condition,)):
            path = stage/condition/f'step_{step:09d}'/'episodes.json'
            if path.is_file():
                initial = read(directory/f'{condition}_initial_qpos.json')
                read_panel(path, run, step, condition, seeds, initial)
            else:
                pending.append(step)
        if pending:
            yield condition, pending


def main():
    parser = ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group()
    command.add_argument('--print-replay-plan', action='store_true')
    command.add_argument('--print-missing-replay-plan', action='store_true',
                         help='Print stages with missing verified checkpoint panels')
    command.add_argument('--replay-steps', nargs=3, metavar=('ARM','SERIES','PHASE'))
    command.add_argument('--print-checkpoint-plan', nargs=3, metavar=('ARM','SERIES','PHASE'),
                         help='Print missing physical checkpoints for each independent test condition')
    args = parser.parse_args()
    for path, expected in read(HISTORY/'provenance.json')['source_sha256'].items():
        if digest(ROOT/path) != expected:
            raise ValueError(f'The archived curriculum has changed: {path}')
    directory = OUTPUT/'open_holdout'
    protocol = STUDY/'S15/F01_registered/protocol.json'
    seeds = read(protocol)['heldout_seeds']
    plans = {series: rows_for(name) for series, name in SERIES.items()}
    if plans['curriculum'][0] != plans['approach-wide'][0]:
        raise ValueError('The wide-approach curriculum no longer shares phase 1 with C09')
    planned_jobs = list(jobs(plans))
    # Finish the matched R1 curriculum and open-start checkpoints first.
    priority = sorted(planned_jobs, key=lambda job: job[0] != 'recovery' or job[1] == 'approach-wide')
    if args.print_replay_plan:
        for arm, series, phase, run in priority:
            print(arm, series, phase, run/'summary.json', sep='\t')
        return
    if args.replay_steps:
        arm, series, phase = args.replay_steps
        print(*replay_steps(arm, series, int(phase), plans, seeds, directory))
        return
    if args.print_checkpoint_plan:
        arm, series, phase = args.print_checkpoint_plan
        for condition, steps in pending_checkpoints(arm, series, int(phase), plans, seeds, directory):
            print(condition, ' '.join(map(str, steps)), sep='\t')
        return
    phases = {series: range(1,len(rows)+1) for series, rows in plans.items()}
    initial, traces, summaries, push_holds = {}, {}, {}, {}
    boundary_policies = []
    verified = reused = 0
    for arm, series, phase, expected_run in planned_jobs:
        stage = directory/arm/series/f'p{phase}'
        boundary = (shared_boundary(arm, series, phase, plans, seeds)
                    if (expected_run/'summary.json').is_file() else None)
        if boundary is not None:
            previous_series, previous_phase, previous_step, previous_run = boundary
            weight = previous_run/f'step_{previous_step:09d}/params.pkl'
            boundary_policies.append(dict(arm=arm, series=series, phase=phase,
                                          source_series=previous_series, source_phase=previous_phase,
                                          source_step=previous_step,
                                          checkpoint_sha256=digest(weight)))
        paths = {(condition, step): stage/condition/f'step_{step:09d}'/'episodes.json'
                 for condition in METRICS for step in STEPS}
        available = {key: path for key, path in paths.items() if path.is_file()}
        if available:
            run, _, _, _ = native_run(arm, phase, plans[series], seeds)
            if run != expected_run:
                raise ValueError(f'Unexpected S16 training source for {stage}')
        for (condition, step), path in available.items():
            anchor = directory/f'{condition}_initial_qpos.json'
            if not anchor.is_file():
                continue
            if condition not in initial:
                initial[condition] = read(anchor)
            scores, summary, continuous_hold = read_panel(path, run, step, condition, seeds, initial[condition])
            key = (phase, condition, step)
            traces.setdefault(key, {})[arm, series] = scores
            summaries.setdefault(key, {})[f'{arm}/{series}'] = summary
            if continuous_hold is not None:
                push_holds.setdefault(key, {})[arm, series] = continuous_hold
            verified += 1
            if series == 'curriculum' and phase == 1:
                traces[key][arm, 'approach-wide'] = scores
                summaries[key][f'{arm}/approach-wide'] = dict(summary, source_series=series)
                if continuous_hold is not None:
                    push_holds[key][arm, 'approach-wide'] = continuous_hold
        if boundary is not None:
            for condition in METRICS:
                old_key = (previous_phase, condition, previous_step)
                new_key = (phase, condition, 0)
                scores = traces.get(old_key, {}).get((arm, previous_series))
                if scores is None:
                    continue
                current = traces.setdefault(new_key, {}).get((arm, series))
                if current is not None:
                    if current != scores:
                        raise ValueError(f'Identical phase-boundary policy produced different scores at {stage}')
                    if condition == 'push960' and (push_holds[new_key][arm, series] !=
                                                  push_holds[old_key][arm, previous_series]):
                        raise ValueError(f'Identical phase-boundary policy produced different holds at {stage}')
                    continue
                traces[new_key][arm, series] = scores
                if condition == 'push960':
                    push_holds.setdefault(new_key, {})[arm, series] = push_holds[old_key][arm, previous_series]
                old = summaries[old_key][f'{arm}/{previous_series}']
                summaries.setdefault(new_key,{})[f'{arm}/{series}'] = dict(
                    old, source_series=previous_series, source_phase=previous_phase, source_step=previous_step)
                reused += 1
    if args.print_missing_replay_plan:
        for arm, series, phase, run in priority:
            if any((arm, series) not in traces.get((phase, condition, step), {})
                   for condition in METRICS for step in STEPS):
                print(arm, series, phase, run/'summary.json', sep='\t')
        return
    points = []
    for (phase,condition,step), values in sorted(traces.items()):
        cumulative = (phase-1)*PHASE_STEPS+step
        first = traces.get((1,condition,0),{})
        learning = {f'{arm}/{series}': paired(scores,first[arm,series])
                    for (arm,series),scores in values.items() if cumulative and (arm,series) in first}
        key = (phase, condition, step)
        point = dict(phase=phase, condition=condition, stage_step=step, cumulative_steps=cumulative,
                     arms=summaries[key], paired=comparisons(values), versus_own_initial=learning)
        if condition == 'push960':
            point['continuous_hold_pairwise'] = comparisons(push_holds[key])
        points.append(point)
    expected = len(planned_jobs)*len(METRICS)*len(STEPS)
    save(directory/'verified_progress.json', dict(protocol_sha256=digest(protocol), seeds=seeds, panels=points,
         verified_panels=verified+reused, physical_panels=verified, reused_boundary_panels=reused,
         boundary_policy_matches=boundary_policies,
         expected_panels=expected, complete=verified+reused==expected,
         curves=learning_curves(traces, phases),
         continuous_hold_curves=learning_curves(push_holds, phases, ('push960',)),
         matched_curves=matched_learning_curves(traces, phases, seeds),
         matched_continuous_hold_curves=matched_learning_curves(push_holds, phases, seeds, ('push960',)),
         curriculum_interaction_curves=curriculum_interaction_curves(traces, phases['open'], seeds),
         continuous_hold_curriculum_interaction_curves=curriculum_interaction_curves(
             push_holds, phases['open'], seeds, ('push960',))))
    print(f'S16 independent panels verified: {verified+reused}/{expected} ({reused} shared boundaries)', flush=True)


if __name__ == '__main__':
    main()
