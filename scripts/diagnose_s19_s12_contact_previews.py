"""Verify when forbidden contact occurs in the saved S12 replay previews."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from run_s19_s12 import ARCHIVE, OUTPUT, PANEL_BATCH, STEPS, TRAINED, check_panel, digest, frozen, read, write


def check_preview(trace, row, config):
    time = trace['time']
    forbidden_force = trace['forbidden_force_n']
    released = time >= config['release_sec']+.5
    forbidden = forbidden_force >= .02
    after = forbidden & released
    loads = trace['loads']
    paired = (loads[:, 0] > .02) & (loads[:, 1:] > .02).any(axis=1)
    withdrawal = (time >= config['release_sec']) & ~released
    final_z = float(trace['vertices'][-1].mean(axis=0)[2])
    minimum_volume = float(trace['min_volume_ratio'].min())
    if (bool(trace['success15'][-1]) != row['success15']
            or float(forbidden_force.max()) != row['forbidden_force_max_n']
            or not np.isclose(final_z, row['final_center_z'], atol=1e-8, rtol=0)
            or minimum_volume != row['min_volume_ratio']):
        raise ValueError(f'Preview contradicts the recorded episode {row["seed"]}')
    limits = {'max_principal_strain': 'max_strain', 'penetration_m': 'max_penetration', 'peak_force_n': 'max_force'}
    violations = {field: int(np.count_nonzero(released & (trace[field] > config[limit])))
                  for field, limit in limits.items()}
    if row['success15'] and (after.any() or any(violations.values())):
        raise ValueError(f'Strict success includes a post-release violation in {row["seed"]}')
    return dict(strict_success=row['success15'], physical_success=row['physical_success15'],
                duration_sec=float(time[-1]), last_center_z_m=final_z, minimum_volume_ratio=minimum_volume,
                paired_contact_intervals_during_withdrawal=int(np.count_nonzero(paired & withdrawal)),
                paired_contact_intervals_after_release=int(np.count_nonzero(paired & released)),
                post_release_forbidden_first_sec=float(time[after][0]) if after.any() else None,
                forbidden_intervals_before_release=int(np.count_nonzero(forbidden & ~released)),
                forbidden_intervals_after_release=int(np.count_nonzero(after)),
                other_post_release_quality_violations=violations)


def audit_previews(arm, step, seed, seeds, anchors):
    label = f'{arm}_s{seed}'
    run = OUTPUT/'training'/label
    step_name = f'step_{step:09d}'
    root = OUTPUT/'heldout/nominal'/label/step_name
    cases = {}
    for index in range(0, len(seeds), PANEL_BATCH):
        batch = seeds[index:index+PANEL_BATCH]
        folder = root/'batches'/f'seed_{batch[0]}'
        if not (folder/'summary.json').is_file():
            break
        weight = digest(run/step_name/'params.pkl')
        rows = check_panel(folder, run, 'nominal', batch, anchors[index:index+len(batch)], weight)
        config = read(folder/'evaluation_config.json')['soft_config']
        filename = folder/f'trajectory_{batch[0]}.npz'
        with np.load(filename, allow_pickle=False) as trace:
            np.testing.assert_allclose(trace['offset'][0], anchors[index], atol=1e-8, rtol=0.)
            cases[batch[0]] = dict(preview_sha256=digest(filename), **check_preview(trace, rows[0], config))
    return cases


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--arm', nargs='+', choices=TRAINED, required=True)
    parser.add_argument('--step', type=int, nargs='+', choices=STEPS, required=True)
    args = parser.parse_args()
    study, _, anchors = frozen()
    if args.seed not in study['train_seeds']:
        parser.error('Training seed not in the frozen S12 protocol')
    seeds = study['conditions']['nominal']['seeds']
    results = {arm: {step: audit_previews(arm, step, args.seed, seeds, anchors['nominal'])
                     for step in args.step} for arm in args.arm}
    write(args.output, dict(protocol_sha256=digest(ARCHIVE/'protocol.json'), seed=args.seed,
                            scope='First saved trajectory of every consecutively committed nominal batch',
                            condition='nominal', previews=results))
    for arm, figures in results.items():
        for step, cases in figures.items():
            print(arm, step, len(cases), 'previews',
                  sum(row['forbidden_intervals_after_release'] > 0 for row in cases.values()), 'post-release violations')


if __name__ == '__main__':
    main()
