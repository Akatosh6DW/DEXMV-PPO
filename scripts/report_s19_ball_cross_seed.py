"""Aggregate only phase- and condition-matched S17 independent episode pairs."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from report_orca_suite import bootstrap_interval
from report_s19_ball import archived_cases, checked_panel, committed_panels, digest, read_cases
from report_s19_ball_friction_failures import summarize as compound_outcomes
from report_s19_cube import convergence
from run_s19_ball_matrix import DEFAULT_FIT, REFERENCE, mapping_aliases
from run_s19_guidance_history import read, save
from s17_ball import CENTER, MAX_STRAIN, STAGES_SEC
from s17_formal_control import BASE_EVAL, BASE_STEPS, COURSE, COURSE_STEPS, MATERIALS, PUSH_EVAL, PUSH_STEPS, REPLICATES


CONTROLS = ('residual','bc','pure')
METRIC = {'nominal':'delivery','single':'sustained','compound':'sustained'}
DELIVERY = {condition: 'delivery' for condition in ('single', 'compound')}
SCORES = (*METRIC.items(), *DELIVERY.items())
THRESHOLDS = (.75, .80, .90, .95)


def reset_setup(row):
    return row['seed'], row['jitter_m'], row['preload']


def episode_setup(row):
    pulses = [(event['start_sec'], event['duration_sec'], event['force_world_n']) for event in row['events']]
    return *reset_setup(row), row['push_n'], pulses


def nominal_terminal(episodes):
    failed = [row for row in episodes if not row['delivery']]
    ended = [row for row in episodes if not row['survived']]
    release_sec, drop_height = float(STAGES_SEC[-2]), float(CENTER[2]) - .10
    result = {key: sum(row[key] for row in episodes) for key in ('lifted', 'strict_hold', 'delivery')}
    return dict(**result, cases=len(episodes), failed=len(failed),
                failed_with_pre_release_only_strain=sum(row['peak_strain'] > MAX_STRAIN
                        and row['post_release_peak_strain'] <= MAX_STRAIN for row in failed),
                failed_with_post_release_strain=sum(row['post_release_peak_strain'] > MAX_STRAIN for row in failed),
                failed_with_volume_limit=sum(row['min_volume_ratio'] <= .05 for row in failed),
                early_termination=dict(cases=len(ended),
                    end_time_counts_sec=dict(sorted(Counter(round(row['simulated_sec'], 2) for row in ended).items())),
                    before_full_release=sum(row['simulated_sec'] < release_sec for row in ended),
                    below_drop_height=sum(row['numerical_ok'] and row['final_center_m'][2] <= drop_height
                                          for row in ended),
                    numerical_failure=sum(not row['numerical_ok'] for row in ended),
                    no_clean_finger_contact=sum(max(row['final_clean_load_n']) <= .02 for row in ended)))


def final_course_diagnostics(material, sources, seeds):
    root = REFERENCE/material
    terminal = {}
    for repeat in REPLICATES:
        name = f'course_s{repeat}_p{len(COURSE)-1}'
        run = root/name
        config = read(run/'config.json')
        source = sources[f'{name}/nominal']
        checkpoint = run/f'step_{COURSE_STEPS:09d}/params.pkl'
        episodes = root/'heldout'/name/'nominal/episodes.json'
        if (config['method'] != 'pure' or config['material'] != material or config['steps'] != COURSE_STEPS
                or config['course'] != COURSE[-1] or not config['incremental']
                or digest(checkpoint) != source['checkpoint_sha256']
                or digest(episodes) != source['episodes_sha256']):
            raise ValueError(f'Archived final curriculum evidence changed at {run}')
        terminal[repeat] = nominal_terminal(read_cases(episodes, seeds))
    return terminal


def parent_weight(root, material, arm, repeat):
    return root/material/f'{arm}_s{repeat}_base'/f'step_{BASE_STEPS:09d}'/'params.pkl'


def compound_endpoint(episodes, material):
    evidence = compound_outcomes(episodes, material)
    short = set(evidence['recovered_but_short'])
    recovered_short = [row['terminal_hold_sec'] for row in episodes if row['seed'] in short]
    return dict(cases=evidence['cases'], sustained=evidence['sustained'], delivery=evidence['delivery'],
                sustained_without_delivery=len(short),
                delivery_without_sustained=sum(row['delivery'] and not row['sustained'] for row in episodes),
                sustained_without_delivery_terminal_holds_sec=recovered_short)


def pool_compound_endpoints(coverage):
    pooled = {}
    for arm in ('recovery', *CONTROLS):
        rows = {repeat: row['compound_endpoint_diagnostics'][arm] for repeat, row in coverage.items()
                if arm in row['compound_endpoint_diagnostics']}
        if not rows:
            continue
        totals = {key: sum(row[key] for row in rows.values())
                  for key in ('cases', 'sustained', 'delivery', 'sustained_without_delivery',
                              'delivery_without_sustained')}
        holds = [seconds for row in rows.values() for seconds in row['sustained_without_delivery_terminal_holds_sec']]
        if len(holds) != totals['sustained_without_delivery'] or any(seconds >= 3.-1e-8 for seconds in holds):
            raise ValueError('S17 compound recovery without delivery must have insufficient terminal hold')
        pooled[arm] = dict(repeats=list(rows), **totals,
                           median_hold_if_recovered_without_delivery_sec=float(np.median(holds)) if holds else None)
    return pooled


def trials(root, material, stage, repeat, required_steps, seeds, sources, fit):
    name = f'recovery_s{repeat}_{stage}'
    run = root/material/name
    results = root/material/f'heldout_{name}'
    if not (results/'metrics.jsonl').is_file():
        return None
    protocol = read(results/'protocol.json')
    stages = protocol['steps']
    recorded, complete, expected_count = committed_panels(results, protocol)
    cfg = read(run/'config.json')
    scene = digest(run/'model.xml')
    mapping = protocol['mapping']
    expected = fit['standard_conditions_mapping'][material]['recovery']
    parent = parent_weight(root, material, 'recovery', repeat) if stage == 'adapt' else None
    if (protocol['seeds'] != seeds or not set(required_steps).issubset(stages)
            or set(protocol['conditions']) != set(METRIC) or mapping != read(run/'s19_mapping.json')
            or mapping['source_sha256'] != fit['source_sha256'] or mapping['fit_sha256'] != fit['fit_sha256']
            or mapping['mode'] != 'recovery' or any(mapping[key] != value for key, value in expected.items())
            or cfg['method'] != 'residual' or cfg['material'] != material
            or bool(cfg.get('parent')) != bool(parent)
            or (parent and (Path(cfg['parent']).resolve() != parent.resolve()
                            or digest(parent) != mapping['parent_sha256']))):
        raise ValueError(f'Candidate does not match the S17 registration at {results}')
    historical_parents = {}
    for arm in CONTROLS:
        directory = REFERENCE/material/f'{arm}_s{repeat}_{stage}'
        historical = read(directory/'config.json')
        old_parent = parent_weight(REFERENCE, material, arm, repeat) if parent else None
        if (historical['method'] != arm or digest(directory/'model.xml') != scene
                or bool(historical.get('parent')) != bool(old_parent)
                or (old_parent and Path(historical['parent']).resolve() != old_parent.resolve())
                or any(cfg[key] != historical[key] for key in
                       ('steps', 'seed', 'material', 'course', 'incremental', 'interval', 'num_envs'))):
            raise ValueError(f'Candidate and historical comparator disagree at {directory}')
        historical_parents[arm] = digest(old_parent) if old_parent else None
    comparisons = {key: {control: {} for control in CONTROLS} for key in SCORES}
    observed = {condition: {} for condition in METRIC}
    audited_pairs = 0
    terminal = {}
    compound = {}
    for step in stages:
        endpoint_resets = None
        weight = run/f'step_{step:09d}/params.pkl'
        if digest(weight) != protocol['checkpoint_sha256'][str(step)]:
            raise ValueError(f'Trained weight changed at {weight}')
        for condition in METRIC:
            row = recorded.get((step, condition))
            if row is None:
                continue
            mapped, totals = checked_panel(results, row, seeds)
            observed[condition][step] = totals
            if step == required_steps[-1]:
                resets = [reset_setup(episode) for episode in mapped]
                if endpoint_resets is not None and endpoint_resets != resets:
                    raise ValueError(f'S17 endpoint conditions do not share resets at {results}')
                endpoint_resets = resets
            endpoint = condition == 'nominal' and step == required_steps[-1]
            compound_at_endpoint = condition == 'compound' and step == required_steps[-1]
            if endpoint:
                terminal['recovery'] = nominal_terminal(mapped)
            if compound_at_endpoint:
                compound['recovery'] = compound_endpoint(mapped, material)
            if step not in required_steps:
                continue
            metrics = [metric for test, metric in SCORES if test == condition]
            candidate = {metric: np.asarray([e[metric] for e in mapped], dtype=float) for metric in metrics}
            for arm in CONTROLS:
                key = f'{arm}_s{repeat}_{stage}'
                old = archived_cases(REFERENCE/material,sources,key,step,condition,seeds)
                if old is None:
                    continue
                if sources[f'{key}/{step:09d}/{condition}']['parent_sha256'] != historical_parents[arm]:
                    raise ValueError(f'Archived S17 policy no longer binds its base checkpoint: {key}')
                if any(episode_setup(a) != episode_setup(b) for a, b in zip(mapped, old, strict=True)):
                    raise ValueError(f'S17 paired reset or applied test configuration differs: {key}/{step}/{condition}')
                audited_pairs += len(old)
                if endpoint:
                    terminal[arm] = nominal_terminal(old)
                if compound_at_endpoint:
                    compound[arm] = compound_endpoint(old, material)
                for metric in metrics:
                    reference = np.asarray([e[metric] for e in old], dtype=float)
                    comparisons[condition, metric][arm][step] = dict(mapped=candidate[metric], archived=reference)
    return comparisons, dict(complete=complete, committed_panels=len(recorded),
                             expected_panels=expected_count, audited_case_pairs=audited_pairs, observed_counts=observed,
                             nominal_terminal_diagnostics=terminal, compound_endpoint_diagnostics=compound)


def per_seed_confirmation(steps, outcomes, repeats):
    grid = np.asarray(steps)
    rates = {arm: values.mean(axis=-1) for arm, values in outcomes.items()}
    results = {}
    for threshold in THRESHOLDS:
        methods = {}
        for arm, values in rates.items():
            curves = [convergence(grid, curve, threshold) for curve in values]
            steps_by_seed = {repeat: curve['confirmation_step'] for repeat, curve in zip(repeats, curves, strict=True)}
            sustained = {repeat: curve['confirmation_step_sustained_to_end']
                         for repeat, curve in zip(repeats, curves, strict=True)}
            methods[arm] = dict(confirmed_steps_by_repeat=steps_by_seed,
                                confirmed_repeats=sum(step is not None for step in steps_by_seed.values()),
                                sustained_to_end_steps_by_repeat=sustained,
                                sustained_to_end_repeats=sum(step is not None for step in sustained.values()),
                                restricted_mean_steps=sum(steps[-1] if step is None else step
                                                          for step in steps_by_seed.values()) / len(repeats))
        results[threshold] = methods
    return results


def paired_confirmation_order(confirmations):
    """Keep unconfirmed runs distinct from an observed tie at the last checkpoint."""
    results = {}
    for threshold, methods in confirmations.items():
        results[threshold] = {}
        for name, step_key in (('two_checkpoints', 'confirmed_steps_by_repeat'),
                               ('through_budget', 'sustained_to_end_steps_by_repeat')):
            mapped, archived = (methods[arm][step_key] for arm in ('mapped', 'archived'))
            order = dict(mapped_earlier=[], archived_earlier=[], tied_confirmed=[], neither_confirmed=[])
            jointly_observed = {}
            for repeat, new_step in mapped.items():
                reference_step = archived[repeat]
                if new_step is not None and reference_step is not None:
                    jointly_observed[repeat] = new_step-reference_step
                if new_step is None and reference_step is None:
                    order['neither_confirmed'].append(repeat)
                elif reference_step is None or (new_step is not None and new_step < reference_step):
                    order['mapped_earlier'].append(repeat)
                elif new_step is None or reference_step < new_step:
                    order['archived_earlier'].append(repeat)
                else:
                    order['tied_confirmed'].append(repeat)
            results[threshold][name] = dict(**order, mapped_minus_archived_steps=jointly_observed)
    return results


def contrast(traces, condition, metric, control, steps):
    all_points = {rep:trial[condition, metric][control] for rep,trial in traces.items()}
    coverage = {step:[rep for rep,points in all_points.items() if step in points] for step in steps}
    panel = {}
    for step, repeats in coverage.items():
        if not repeats:
            continue
        stacks = {arm:np.stack([all_points[r][step][arm] for r in repeats]) for arm in ('mapped','archived')}
        diff = stacks['mapped']-stacks['archived']
        panel[step] = dict(repeats=repeats,counts={arm:int(value.sum()) for arm,value in stacks.items()},
                           counts_by_repeat={arm:dict(zip(repeats, value.sum(axis=1).tolist(), strict=True))
                                             for arm,value in stacks.items()},
                           cases_per_repeat=diff.shape[1],net_difference=float(diff.mean()),
                           gained=int((diff>0).sum()),lost=int((diff<0).sum()),
                           crossed_bootstrap_95=bootstrap_interval(diff) if len(repeats)>1 else None)
        if step == 0:
            continue
        paired_repeats = [repeat for repeat in repeats if 0 in all_points[repeat]]
        if paired_repeats:
            changes = {arm: np.stack([all_points[r][step][arm]-all_points[r][0][arm] for r in paired_repeats])
                       for arm in ('mapped', 'archived')}
            delta = changes['mapped']-changes['archived']
            panel[step]['change_from_zero'] = dict(
                repeats=paired_repeats, counts={arm: int(value.sum()) for arm, value in changes.items()},
                net_difference=float(delta.mean()),
                crossed_bootstrap_95=bootstrap_interval(delta) if len(paired_repeats)>1 else None)
    eligible = [rep for rep,points in all_points.items() if set(steps).issubset(points)]
    curves = {}
    auc_effects = {}
    threshold_confirmation = {}
    if eligible:
        outcomes = {arm: np.stack([[all_points[r][step][arm] for step in steps] for r in eligible])
                    for arm in ('mapped', 'archived')}
        for arm, values in outcomes.items():
            ratings = values.mean(axis=(0, 2))
            curves[arm] = dict(rates=ratings.tolist(), **convergence(np.asarray(steps),ratings,.75))
        threshold_confirmation = per_seed_confirmation(steps, outcomes, eligible)
        differences = outcomes['mapped']-outcomes['archived']
        auc = np.trapezoid(differences, steps, axis=1)/(steps[-1]-steps[0])
        for name, values in (('raw', auc), ('above_initial', auc-differences[:, 0])):
            auc_effects[name] = dict(difference=float(values.mean()),
                                     crossed_bootstrap_95=bootstrap_interval(values) if len(eligible)>1 else None)
    return dict(points=panel, curve_repeats=eligible, curves=curves, auc_effects=auc_effects,
                confirmation_by_training_repeat=threshold_confirmation,
                paired_threshold_confirmation=paired_confirmation_order(threshold_confirmation),
                auc_difference_after_initial_adjustment=auc_effects.get('above_initial', {}).get('difference'))


def stage_transitions(before, after, metrics):
    result = {condition: {} for condition in metrics}
    for condition, metric in metrics.items():
        panel = condition, metric
        for control in CONTROLS:
            repeats = [repeat for repeat in before if repeat in after
                       and BASE_STEPS in before[repeat][panel][control]
                       and PUSH_STEPS in after[repeat][panel][control]]
            if not repeats:
                continue
            outcomes, arm_changes = {}, {}
            for arm in ('mapped', 'archived'):
                old = np.stack([before[r][panel][control][BASE_STEPS][arm] for r in repeats])
                new = np.stack([after[r][panel][control][PUSH_STEPS][arm] for r in repeats])
                change = new-old
                arm_changes[arm] = change
                outcomes[arm] = dict(before=int(old.sum()), after=int(new.sum()), gained=int((change>0).sum()),
                                     lost=int((change<0).sum()), mean_change=float(change.mean()))
            effect = arm_changes['mapped']-arm_changes['archived']
            result[condition][control] = dict(repeats=repeats, cases=int(effect.size), outcomes=outcomes,
                net_difference=float(effect.mean()), crossed_bootstrap_95=bootstrap_interval(effect) if len(repeats)>1 else None)
    return result


def delivery_disturbance_interaction(traces, step):
    comparisons = {}
    for condition in DELIVERY:
        comparisons[condition] = {}
        for control in CONTROLS:
            pairs, repeats = [], []
            for repeat, trial in traces.items():
                nominal = trial['nominal', 'delivery'][control].get(step)
                under_push = trial[condition, 'delivery'][control].get(step)
                if nominal is None or under_push is None:
                    continue
                pairs.append([under_push[arm]-nominal[arm] for arm in ('mapped', 'archived')])
                repeats.append(repeat)
            if not pairs:
                continue
            mapped, archived = np.moveaxis(np.asarray(pairs), 1, 0)
            effect = mapped-archived
            comparisons[condition][control] = dict(step=step, repeats=repeats, cases=int(effect.size),
                changes_from_nominal=dict(mapped=float(mapped.mean()), archived=float(archived.mean())),
                net_difference=float(effect.mean()),
                crossed_bootstrap_95=bootstrap_interval(effect) if len(repeats)>1 else None)
    return comparisons


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--fit', type=Path, default=DEFAULT_FIT)
    args = parser.parse_args()
    protocol = REFERENCE/'protocol.json'
    if digest(protocol) != (REFERENCE/'protocol.sha256').read_text().strip():
        raise ValueError('The registered S17 protocol changed')
    frozen = read(protocol)
    source_sha = frozen['sources']['artifacts/orca_benchmark_suite/S17/inputs/grasp_plan.json']
    fit = mapping_aliases(args.fit)
    if source_sha != fit['source_sha256']:
        raise ValueError('The S17 shared video grasp plan changed')
    sources = read(REFERENCE/'analysis/results.json')['sources']
    materials = {}
    for material in MATERIALS:
        stages = {}
        by_stage = {}
        for stage,steps in (('base',BASE_EVAL),('adapt',PUSH_EVAL)):
            traces = {}
            coverage = {}
            for repeat in REPLICATES:
                result = trials(args.root,material,stage,repeat,steps,frozen['heldout'],sources[material],fit)
                if result is not None:
                    traces[repeat], coverage[repeat] = result
            complete = [repeat for repeat, record in coverage.items() if record['complete']]
            stages[stage] = dict(repeats=complete, pending_repeats=[r for r in REPLICATES if r not in complete],
                partial_repeats=[r for r in coverage if r not in complete], verified_panels_by_repeat=coverage,
                conditions={condition:dict(metric=metric, comparators={
                    arm: contrast(traces, condition, metric, arm, steps) for arm in CONTROLS})
                    for condition, metric in METRIC.items()},
                complete_grasp={condition: {arm: contrast(traces, condition, metric, arm, steps)
                                 for arm in CONTROLS} for condition, metric in DELIVERY.items()},
                delivery_disturbance_interaction=delivery_disturbance_interaction(traces, steps[-1]),
                ordinary_compound_endpoints=pool_compound_endpoints(coverage))
            by_stage[stage] = traces
        stages['base_to_adapt'] = stage_transitions(by_stage['base'], by_stage['adapt'], METRIC)
        stages['base_to_adapt_complete_grasp'] = stage_transitions(by_stage['base'], by_stage['adapt'], DELIVERY)
        stages['historical_final_course_nominal'] = final_course_diagnostics(material, sources[material], frozen['heldout'])
        materials[material] = stages
    save(args.root/'cross_seed_progress.json',dict(materials=materials, mapping_aliases=fit))
    print({material:{stage:study[stage]['repeats'] for stage in ('base', 'adapt')}
           for material, study in materials.items()},flush=True)


if __name__ == '__main__':
    main()
