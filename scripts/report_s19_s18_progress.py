"""Verify completed S18 holdout replicates against both frozen selection locks."""

from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import report_s18_study as report
import s18_study as study
from report_orca_suite import bootstrap_interval
from report_s19_cube import convergence
from s17_ball import DT, MAX_FORCE, MAX_PENETRATION, MAX_STRAIN
from s18_physics import START
from run_s19_s18 import CHECKPOINTS, HISTORY, OUTPUT, TRAIN_SEEDS, map_protocol, profiles, read, write


def verified_data(directory, lock, lock_hash, seeds):
    for seed in seeds:
        folder = directory / f'test_{seed}'
        scheduled = study.test_specs(lock['selections'][str(seed)])
        declared = read(folder/'protocol.json')['cases']
        captured = [item['spec'] for item in study.read_profiles(folder)]
        if declared != captured or declared != json.loads(json.dumps(scheduled)):
            raise ValueError(f'S18 held-out cases differ from the lock: {folder}')
    with patch.object(report, 'FIT_SEEDS', seeds):
        data, coverage, _ = report.read_test(directory, lock, lock_hash)
    return data, coverage


def physical_diagnostics(data):
    """Count overlapping failure indicators on the registered 0.04 rad replay."""
    groups = defaultdict(list)
    for (_, context, cap, method, _), (perturbed, _) in data.items():
        if cap == .04 and method == 'phase':
            groups[context].append(perturbed)
    result = {}
    for context, rows in groups.items():
        result[context] = dict(
            cases=len(rows), succeeded=sum(row['sustained'] for row in rows),
            terminated_in_prefix=sum(row['through_tick'] < START for row in rows),
            terminated_before_first_pulse=sum(
                row['through_tick'] <= round(row['events'][0]['start_sec']/DT) for row in rows),
            excessive_pre_pulse_strain=sum(row['phase_strain'][0] > MAX_STRAIN for row in rows),
            excessive_full_strain=sum(max(row['phase_strain']) > MAX_STRAIN for row in rows),
            excessive_force=sum(row['peak_force_n'] > MAX_FORCE for row in rows),
            excessive_penetration=sum(row['depth_m'] > MAX_PENETRATION for row in rows),
            forbidden_contact=sum(row['forbidden_n'] >= .02 for row in rows),
            numerical_failure=sum(not row['numerical_ok'] for row in rows),
            ready_for_first_pulse=sum(row['events'][0]['ready'] for row in rows),
            all_pulses_applied=sum(all(event['applied'] for event in row['events']) for row in rows),
            all_pulse_windows_recovered=sum(all(event['sustained'] for event in row['events']) for row in rows),
            positive_residual=sum(row['max_residual_rad'] > 1e-9 for row in rows),
            clipped_residual=sum(row['clipped_ticks'] > 0 for row in rows),
        )
    return result


def feedback_effects(data, fit_seeds):
    """Compare feedback to zero correction from the same selected grasp and reset."""
    contexts, reset_seeds = study.SPLITS['test']

    def observations(fit_seed, context, cap, seed):
        feedback, _ = data[fit_seed, context, cap, 'phase', seed]
        zero, _ = data[fit_seed, context, cap, 'selected_zero', seed]
        identity = ('candidate', 'seed', 'pushed')
        if (any(feedback[key] != zero[key] for key in identity) or zero['cap'] != 0 or feedback['cap'] != cap
                or [event['start_sec'] for event in feedback['events']] != [event['start_sec'] for event in zero['events']]):
            raise ValueError(f'S18 feedback and zero-correction cases differ: {fit_seed}/{context}/{seed}')
        return int(feedback['sustained']), int(zero['sustained'])

    def summarize(scores):
        difference = scores[...,0]-scores[...,1]
        # Pool contexts within each fit-seed/reset pair before resampling shared resets.
        unit_effect = difference.mean(axis=1) if difference.ndim == 3 else difference
        return dict(cases=int(difference.size), feedback_successes=int(scores[...,0].sum()),
                    zero_correction_successes=int(scores[...,1].sum()), wins=int((difference > 0).sum()),
                    losses=int((difference < 0).sum()), net_difference=float(difference.mean()),
                    crossed_bootstrap_95=bootstrap_interval(unit_effect) if len(fit_seeds)>1 else None)

    caps = sorted({cap for _, _, cap, method, _ in data if method == 'phase'})
    result = {}
    for cap in caps:
        scores = np.asarray([[[observations(fit, context, cap, seed) for seed in reset_seeds]
                              for context in contexts] for fit in fit_seeds])
        result[cap] = {context: summarize(scores[:, index]) for index, context in enumerate(contexts)}
        result[cap]['all'] = summarize(scores)
    return result


def learning_contrasts(raw, steps):
    if not raw['recovery_R1']:
        return {}
    mapped, original = (np.asarray(raw[name], dtype=float) for name in ('recovery_R1','original'))
    if mapped.shape != original.shape or not (np.isin(mapped,[0,1]).all() and np.isin(original,[0,1]).all()):
        raise ValueError('S18 learning contrasts require paired binary scores')
    contexts = study.SPLITS['test'][0]
    # The same reset seeds appear under every material and disturbance context.
    delta = mapped-original
    panels = dict(zip(contexts, np.moveaxis(delta,1,0), strict=True))
    panels['all'] = delta.mean(axis=1)
    effects = {}
    for context, scores in panels.items():
        area = np.trapezoid(scores,steps,axis=1)/steps[-1]
        start = scores[:,0,:]
        endpoints = {'zero':start, 'terminal':scores[:,-1,:], 'auc':area, 'auc_above_initial':area-start}
        effects[context] = {key:dict(net_difference=float(values.mean()),
                                    crossed_bootstrap_95=bootstrap_interval(values) if len(values)>1 else None,
                                    by_fit_seed=values.mean(axis=1).tolist()) for key, values in endpoints.items()}
    return effects


def verified_curves(fit_seeds, variants):
    contexts, seeds = study.SPLITS['test']
    cap = .04
    early_steps = CHECKPOINTS[:-1]
    root = OUTPUT/'independent_convergence'
    steps = np.asarray(CHECKPOINTS)
    curves = {}
    raw = {name: [] for name in variants}
    for fit_seed in fit_seeds:
        if not all((root/name/f's{fit_seed}_{step}'/'complete.json').is_file()
                   for name, step in product(variants, early_steps)):
            continue
        for name, (directory, lock, lock_hash, terminal) in variants.items():
            candidates = {row['context']: row['phase'] for row in lock['selections'][str(fit_seed)]
                          if row['cap'] == cap}
            specs = [(context, candidates[context], seed, (cap,)) for context, seed in product(contexts, seeds)]
            scores = {ctx: [] for ctx in contexts}
            for step in early_steps:
                folder = root/name/f's{fit_seed}_{step}'
                policy = directory/f'ppo_{fit_seed-100}/policy_{step:06d}.npz'
                data = study.index(profiles(folder, specs, policy, 1, 'curve',
                                           dict(lock_sha256=lock_hash, seed=fit_seed, step=step)))
                for context in contexts:
                    rows = [data[context, seed, candidates[context], True, cap] for seed in seeds]
                    for row in rows:
                        report.validate_physical(row, context)
                    scores[context].append([row['sustained'] for row in rows])
            for context in contexts:
                scores[context].append([terminal[fit_seed, context, cap, 'phase', seed][0]['sustained']
                                        for seed in seeds])
            raw[name].append([scores[context] for context in contexts])
            scores = {context: [sum(point) for point in sequence] for context, sequence in scores.items()}
            scores['all'] = [sum(values) for values in zip(*scores.values(), strict=True)]
            panel = curves.setdefault(fit_seed, {})
            panel[name] = {}
            for context, counts in scores.items():
                total = len(seeds)*(len(contexts) if context == 'all' else 1)
                values = np.asarray(counts)/total
                curve = convergence(steps, values, .75)
                curve['auc_above_initial'] = curve['auc']-values[0]
                panel[name][context] = dict(cases=total, successes=counts, curve=curve)
    return dict(cap_rad=cap, steps=list(CHECKPOINTS), paired_fit_seeds=list(curves), by_fit_seed=curves,
                learning_contrasts=learning_contrasts(raw,steps))


def selection_costs(directory, lock):
    terminal_step = CHECKPOINTS[-1]
    probe = directory/f'ppo_{TRAIN_SEEDS[0]}/policy_{terminal_step:06d}.npz'
    feedback_hash = study.digest(probe)
    costs = {}
    for name in ('train-data','valid-data','tight-train-data','tight-valid-data'):
        folder = directory/name
        protocol = read(folder/'protocol.json')
        if Path(protocol['policy']).resolve() != probe.resolve() or protocol['policy_sha256'] != feedback_hash:
            raise ValueError(f'Ranker label feedback differs from the frozen training checkpoint at {folder}')
        profiles = study.read_profiles(folder)
        replay_steps = sum(min(item['rollouts'][0]['through_tick'], START)
                           + sum(max(0,row['through_tick']-START) for row in item['rollouts']) for item in profiles)
        if replay_steps != read(folder/'complete.json')['replay_control_steps']:
            raise ValueError(f'Ranker label interactions disagree with raw replays at {folder}')
        costs[name] = replay_steps
    fixed_matches = [row['phase'] == row['robust_fixed'] for selection in lock['selections'].values() for row in selection]
    return dict(selection_probe_policy_sha256=feedback_hash, selection_probe_training_steps=terminal_step,
                selection_label_control_steps_by_split=costs, selection_label_control_steps=sum(costs.values()),
                shared_mapping_control_steps=lock.get('mapping',{}).get('shared_mapping_control_steps'),
                phase_equals_empirical_fixed=sum(fixed_matches), registered_selection_count=len(fixed_matches))


def main():
    seeds = [seed for seed in study.FIT_SEEDS if (OUTPUT/f'test_{seed}/complete.json').is_file()]
    if not seeds:
        raise ValueError('There are no completed S18 held-out seeds')
    original_lock, original_hash = study.check_freeze(HISTORY/'rankers')
    with patch.object(study, 'STUDY', OUTPUT):
        mapped_lock, mapped_hash = study.check_freeze(OUTPUT/'rankers')
    if mapped_lock['mapping'] != map_protocol():
        raise ValueError('The locked S18 mapping differs from the R1 fit')
    mapped, mapped_rollouts = verified_data(OUTPUT, mapped_lock, mapped_hash, seeds)
    original, original_rollouts = verified_data(HISTORY, original_lock, original_hash, seeds)
    if mapped.keys() != original.keys():
        raise ValueError('The S18 studies use different held-out cases')

    groups = defaultdict(list)
    for key in mapped:
        seed, context, cap, method, _ = key
        outcome = (mapped[key][0]['sustained'], original[key][0]['sustained'])
        for name in (context, 'all'):
            groups[seed, name, cap, method].append(outcome)
            groups['pooled', name, cap, method].append(outcome)

    def rows(replicates):
        result = []
        for (seed, context, cap, method), pairs in groups.items():
            if seed not in replicates:
                continue
            result.append(dict(fit_seed=seed, context=context, cap=cap, method=method, cases=len(pairs),
                               recovery_R1=sum(a for a, _ in pairs), historical=sum(b for _, b in pairs),
                               gained=sum(a > b for a, b in pairs), lost=sum(a < b for a, b in pairs)))
        return result

    pooled = rows({'pooled'})
    independent = verified_curves(seeds, {
        'original': (HISTORY, original_lock, original_hash, original),
        'recovery_R1': (OUTPUT, mapped_lock, mapped_hash, mapped),
    })
    write(OUTPUT/'completed_holdout_progress.json', dict(
        completed_fit_seeds=seeds, expected_seeds=list(study.FIT_SEEDS), mapped_lock_sha256=mapped_hash,
        historical_lock_sha256=original_hash, physical_rollouts=mapped_rollouts,
        historical_physical_rollouts=original_rollouts, rows=rows(seeds), pooled=pooled,
        selection_costs={'recovery_R1':selection_costs(OUTPUT,mapped_lock),
                         'original':selection_costs(HISTORY,original_lock)},
        feedback_effects={'recovery_R1':feedback_effects(mapped,seeds), 'original':feedback_effects(original,seeds)},
        diagnostics=dict(cap_rad=.04, method='phase', recovery_R1=physical_diagnostics(mapped),
                         historical=physical_diagnostics(original)), independent_curves=independent))
    print('Completed S18 held-out seeds:', seeds, 'physical rollouts:', mapped_rollouts)
    print('Verified paired S18 learning curves:', independent['paired_fit_seeds'])
    for row in pooled:
        if row['cap'] == .04 and row['method'] == 'phase':
            print(row)


if __name__ == '__main__':
    main()
