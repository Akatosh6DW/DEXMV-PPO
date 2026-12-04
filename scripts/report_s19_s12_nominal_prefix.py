"""Compare S12 residual learning on the common verified prefix of initial states."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from run_s19_s12 import (ARCHIVE, EVALUATION_PROGRESS, OUTPUT, PANEL_BATCH, STEPS, TRAINED,
                         check_committed_groups, check_panel, digest, failed_quality, frozen_condition, mapping,
                         nominal_learning_curves, read, verify_training, write)


def matched_prefix(study, anchors, seed, reference, methods, *, include_committed_groups=False):
    cases = study['conditions']['nominal']['seeds']
    jobs = {row['method']: row for row in study['jobs'] if row['seed'] == seed}
    panels = {}
    for arm in methods:
        label = f'{arm}_s{seed}'
        run = OUTPUT/'training'/label
        mapped = arm == 'recovery_R1'
        verify_training(study, jobs['residual' if mapped else arm], run, reference if mapped else None)
        for step in STEPS:
            path = OUTPUT/'heldout/nominal'/label/f'step_{step:09d}'
            weight = digest(run/f'step_{step:09d}/params.pkl')
            rows = []
            for offset in range(0, len(cases), PANEL_BATCH):
                batch = cases[offset:offset+PANEL_BATCH]
                folder = path/'batches'/f'seed_{batch[0]}'
                offsets = anchors[offset:offset+len(batch)]
                if (folder/'summary.json').is_file():
                    rows.extend(check_panel(folder, run, 'nominal', batch, offsets, weight))
                    continue
                if include_committed_groups and (folder/EVALUATION_PROGRESS).is_file():
                    rows.extend(check_committed_groups(folder, run, 'nominal', batch, offsets, weight))
                break
            panels[step, label] = rows
    count = min(map(len, panels.values()))
    if not count:
        raise ValueError('No completed common batch exists through all registered checkpoints')
    for key, rows in panels.items():
        if [row['seed'] for row in rows[:count]] != cases[:count]:
            raise ValueError(f'Mismatched S12 initial-state prefix at {key}')
    return cases, {key: rows[:count] for key, rows in panels.items()}


def case_disagreements(panels, seed, comparator):
    changes = {}
    for step in STEPS:
        recovery = panels[step, f'recovery_R1_s{seed}']
        baseline = panels[step, f'{comparator}_s{seed}']
        changes[step] = dict(
            strict_success_only_with_recovery=[a['seed'] for a, b in zip(recovery, baseline, strict=True)
                                               if a['success15'] and not b['success15']],
            strict_success_only_with_reference=[b['seed'] for a, b in zip(recovery, baseline, strict=True)
                                                if not a['success15'] and b['success15']])
    return changes


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--controls', choices=TRAINED[1:], nargs='+', default=('residual',))
    parser.add_argument('--include-committed-groups', action='store_true',
                        help='Allow verified worker groups from the next incomplete batch')
    args = parser.parse_args()
    if len(args.controls) != len(set(args.controls)):
        parser.error('Select distinct control methods')
    study, anchors = frozen_condition('nominal')
    if args.seed not in study['train_seeds']:
        parser.error('Training seed must be registered for S12')
    reference, _ = mapping()
    methods = ('recovery_R1', *args.controls)
    cases, panels = matched_prefix(study, anchors, args.seed, reference, methods,
                                   include_committed_groups=args.include_committed_groups)
    outcomes = {('nominal', step, label): dict(strict=np.asarray([row['success15'] for row in rows], dtype=float))
                for (step, label), rows in panels.items()}
    curves, effects = nominal_learning_curves(dict(study, train_seeds=[args.seed]), outcomes, 'recovery_R1', args.controls)
    counts = {}
    failure_markers = {}
    config = read(ARCHIVE/'evaluation/nominal/reference/evaluation_config.json')['soft_config']
    for arm in methods:
        label = f'{arm}_s{args.seed}'
        rows = [panels[step, label] for step in STEPS]
        counts[label] = {field: [sum(case[key] for case in trials) for trials in rows]
                         for field, key in (('strict', 'success15'), ('physical', 'physical_success15'))}
        failure_markers[label] = {step: failed_quality(trials, config) for step, trials in zip(STEPS, rows, strict=True)}
    paired_changes = {comparator: case_disagreements(panels, args.seed, comparator) for comparator in args.controls}
    num_matched = len(next(iter(panels.values())))
    result = dict(protocol_sha256=digest(ARCHIVE/'protocol.json'), training_seed=args.seed, condition='nominal',
                  matched_test_seeds=cases[:num_matched], expected_test_seeds=len(cases), online_steps=STEPS,
                  counts=counts, convergence=curves, paired_comparisons=effects)
    if args.include_committed_groups:
        result['includes_committed_worker_groups'] = True
    if len(args.controls) == 1:
        result['paired_case_disagreements'] = paired_changes[args.controls[0]]
    else:
        result['paired_case_disagreements_by_comparator'] = paired_changes
    result['whole_episode_markers_among_strict_failures'] = failure_markers
    write(args.output, result)
    print(f'S12 matched nominal cases through {STEPS[-1]} steps: {num_matched}/{len(cases)}', flush=True)


if __name__ == '__main__':
    main()
