"""Compare S12 learning curves on the same committed independent batches."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from run_s19_s12 import (ARCHIVE, OUTPUT, PANEL_BATCH, STEPS, TRAINED, check_panel, digest, frozen,
                         nominal_learning_curves, panel_outcomes, read, write)


def committed_curve(training_seed, controls, horizon):
    study, _, anchors = frozen()
    if training_seed not in study['train_seeds']:
        raise ValueError('Training seed must come from the frozen S12 protocol')
    steps = STEPS[:STEPS.index(horizon)+1]
    condition = 'nominal'
    planned_seeds = study['conditions'][condition]['seeds']
    paths = {}
    for arm in (TRAINED[0], *controls):
        label = f'{arm}_s{training_seed}'
        run = OUTPUT/'training'/label
        for step in steps:
            point = f'step_{step:09d}'
            directory = OUTPUT/'heldout'/condition/label/point/'batches'
            paths[condition, step, label] = (directory, run, digest(run/point/'params.pkl'))
    matched, trials = [], {key: [] for key in paths}
    for offset in range(0, len(planned_seeds), PANEL_BATCH):
        batch = planned_seeds[offset:offset+PANEL_BATCH]
        case_anchors = anchors[condition][offset:offset+len(batch)]
        folders = {key: paths[key][0]/f'seed_{batch[0]}' for key in paths}
        if not all((folder/'summary.json').is_file() for folder in folders.values()):
            break
        for key, folder in folders.items():
            _, run, weight = paths[key]
            trials[key].extend(check_panel(folder, run, condition, batch, case_anchors, weight))
        matched.extend(batch)
    if not matched:
        raise ValueError('No common committed batch at every compared checkpoint')
    outcomes = {}
    for key, rows in trials.items():
        first = paths[key][0]/f'seed_{matched[0]}'
        outcomes[key] = panel_outcomes(rows, read(first/'evaluation_config.json')['soft_config'])
    curves, comparisons = nominal_learning_curves(dict(train_seeds=[training_seed]), outcomes, TRAINED[0],
                                                  controls, horizon=horizon)
    return dict(protocol_sha256=digest(ARCHIVE/'protocol.json'), training_seed=training_seed, condition=condition,
                matched_test_seeds=matched, expected_test_seeds=len(planned_seeds), online_steps=steps,
                counts={label: dict(strict=[int(outcomes[condition, step, label]['strict'].sum()) for step in steps],
                                    physical=[outcomes[condition, step, label]['physical'] for step in steps])
                        for label in curves}, convergence=curves, paired_comparisons=comparisons)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--controls', nargs='+', choices=TRAINED[1:], default=['residual'])
    parser.add_argument('--horizon', type=int, choices=STEPS[1:], default=STEPS[-1])
    args = parser.parse_args()
    if len(args.controls) != len(set(args.controls)):
        parser.error('Comparison methods must be distinct')
    report = committed_curve(args.seed, args.controls, args.horizon)
    write(args.output, report)
    print(f"Verified {len(report['matched_test_seeds'])}/{report['expected_test_seeds']} common S12 initial states.")


if __name__ == '__main__':
    main()
