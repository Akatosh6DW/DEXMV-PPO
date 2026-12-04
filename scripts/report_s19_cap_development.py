"""Verify fixed-wrist CAP development scores and locate post-release failures."""

from argparse import ArgumentParser
import csv
from pathlib import Path
import sys

import numpy as np

from run_s19_fixed_cap import STEPS, fitted, write
from s19_fixed_cap_scout import ROOT, TRAINING, audit, digest, read


OUTPUT = ROOT/'artifacts/orca_benchmark_suite/S19/CAP_F01'


def stage_counts(trace):
    after_release = trace['alive'].astype(bool) & trace['released'].astype(bool)
    clearance = after_release & (trace['lift'] >= .018)
    grasp = clearance & trace['paired'].astype(bool)
    clean = trace['valid'].astype(bool) & trace['alive'].astype(bool)
    return dict(cases=len(after_release), released=int(after_release.any(axis=1).sum()),
                reached_clearance=int(clearance.any(axis=1).sum()),
                reached_clearance_with_pair=int(grasp.any(axis=1).sum()),
                entered_valid_hold=int(clean.any(axis=1).sum()),
                peak_post_release_lift_mm=[float(trace['lift'][i][row].max()*1000) if row.any() else None
                                           for i, row in enumerate(after_release)])


def run_curve(run, protocol, environment, training_seed, seeds, reference_initial, *, preview_only):
    from audit_oakink_cap_run import score_trace

    config_path = run/'run_config.json'
    config = read(config_path)
    expected = dict(seed=training_seed, model_sha256=digest(Path(protocol['model'])/'model.xml'),
                    reference_sha256=digest(protocol['reference']), steps=STEPS[-1],
                    evals=len(STEPS), eval_start=seeds[0], eval_count=len(seeds), evaluation_seeds=seeds)
    if any(config[key] != value for key, value in expected.items()):
        raise ValueError(f'CAP development inputs changed at {run}')
    with (run/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    budgets = [int(row['step']) for row in rows]
    if not rows or budgets != list(STEPS[:len(rows)]) or (not preview_only and budgets != list(STEPS)):
        raise ValueError(f'Unexpected CAP development budgets at {run}')
    points = []
    for step, row in zip(budgets, rows, strict=True):
        folder = run/f'step_{step:09d}'
        path = folder/'trajectories.npz'
        with np.load(path, allow_pickle=False) as trace:
            outcome = score_trace(environment, trace)
            details = stage_counts(trace)
            initial = trace['reset_qpos'][:, 0]
        if len(initial) != (2 if preview_only else len(seeds)):
            raise ValueError(f'Unexpected CAP trace coverage at {path}')
        np.testing.assert_array_equal(initial, reference_initial[:len(initial)])
        evidence = dict(trajectory_sha256=digest(path), checkpoint_sha256=digest(folder/'params.pkl'))
        if preview_only:
            episodes_path = folder/'episodes.json'
            episodes = read(episodes_path)
            for key, values in outcome.items():
                if len(episodes[key]) != len(seeds):
                    raise ValueError(f'Unexpected CAP scoring coverage at {episodes_path}')
                np.testing.assert_allclose(episodes[key][:len(initial)], values, atol=1e-5, rtol=0)
            evidence['episodes_sha256'] = digest(episodes_path)
        else:
            episodes = outcome
        for key, metric in (('success', 'success'), ('released', 'release_rate'), ('best_hold', 'mean_best_hold_s')):
            np.testing.assert_allclose(np.mean(episodes[key]), float(row[metric]), atol=1e-6, rtol=0)
        points.append(dict(online_steps=step, released=int(np.count_nonzero(episodes['released'])),
                           complete_success=int(np.count_nonzero(episodes['success'])),
                           any_valid_hold=int(np.count_nonzero(episodes['best_hold'])),
                           mean_max_degrees=float(row['mean_max_degrees']), trace_details=details, **evidence))
    first_all_release = next((point['online_steps'] for point in points if point['released'] == len(seeds)), None)
    return dict(config_sha256=digest(config_path), complete_budget=budgets[-1] == STEPS[-1],
                first_all_release_steps=first_all_release, points=points)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int)
    args = parser.parse_args()
    protocol, _ = audit()
    if args.seed not in protocol['seeds']:
        parser.error('Use a registered CAP training seed')
    sys.path.insert(0, str(ROOT/'Aero-Hand/sim_rl/mujoco_playground'))
    from oakink_cap_env import OakInkCap

    environment = OakInkCap(protocol['model'], protocol['reference'], 'residual', True)
    start, count = (protocol['configuration'][key] for key in ('eval_start', 'eval_count'))
    seeds = list(range(start, start+count))
    baseline = TRAINING/f's{args.seed}_residual'
    with np.load(baseline/'step_000000000/trajectories.npz', allow_pickle=False) as trace:
        initial = trace['reset_qpos'][:, 0]
    data = {}
    for arm in ('residual', 'guided', 'pure'):
        data[f'archived_{arm}_gpu'] = run_curve(TRAINING/f's{args.seed}_{arm}', protocol,
                                               environment, args.seed, seeds, initial, preview_only=False)
    mapped = OUTPUT/'training'/f'recovery_R1_s{args.seed}'
    _, binding = fitted(protocol)
    if read(mapped/'run_config.json')['s19']['mapping'] != binding:
        raise ValueError(f'Unexpected CAP mapping at {mapped}')
    data['recovery_R1_cpu'] = run_curve(mapped, protocol, environment, args.seed, seeds, initial, preview_only=True)
    output = OUTPUT/'training'/f'development_s{args.seed}.json'
    write(output, dict(training_seed=args.seed, development_seeds=seeds, paired_preview_seeds=seeds[:2],
                       comparison_scope='development_cases_CPU_R1_vs_archived_GPU', curves=data))
    print(output, flush=True)


if __name__ == '__main__':
    main()
