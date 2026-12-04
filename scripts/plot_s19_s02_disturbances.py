"""Plot S02's paired residual-policy endpoints and changes under disturbances."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_s19_s02_curves import STYLES


CONDITIONS = {
    'B0_nominal': 'Nominal',
    'B1_position': 'Position offset',
    'B2_yaw': 'Yaw offset',
    'B3_friction': 'Low friction',
    'B4_mass': 'Double mass',
    'B5_push': 'Single push',
}


def matched_rows(report, comparator='original'):
    endpoints = report['cpu_matched'][comparator]
    disturbances = report['cpu_disturbance_sensitivity'][comparator]
    nominal = endpoints['B0_nominal']
    seeds = nominal['training_seeds']
    cases = nominal['cases_per_seed']
    table, effects = [], []
    for condition in CONDITIONS:
        row = endpoints[condition]
        if row['training_seeds'] != seeds or row['cases_per_seed'] != cases:
            raise ValueError('All conditions must have the same matched training seeds and episode counts')
        table.append([sum(row[key])/(len(seeds)*cases) for key in ('mapped_counts', 'comparator_counts')])
        if condition != 'B0_nominal':
            effect = disturbances[condition]
            if effect['training_seeds'] != seeds or effect['cases_per_seed'] != cases:
                raise ValueError('A disturbance contrast has different training seeds or episode counts')
            effects.append([effect['difference_in_change'], *effect['interval_95']])
    rates = np.asarray(table)
    gain = np.asarray(effects)
    nominal_adjusted = rates[1:]-rates[0]
    np.testing.assert_allclose(gain[:, 0], nominal_adjusted[:, 0]-nominal_adjusted[:, 1], atol=1e-12, rtol=0.)
    return seeds, cases, rates*100, gain*100


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--comparator', default='original',
                        choices=tuple(method for method in STYLES if method != 'recovery_R1'))
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    seeds, cases, rates, effects = matched_rows(report, args.comparator)

    figure, (endpoint_ax, shift_ax) = plt.subplots(1, 2, sharey=True, figsize=(8.6, 3.85))
    y = np.arange(len(CONDITIONS))
    endpoint_ax.hlines(y, rates.min(axis=1), rates.max(axis=1), color='#aeb4b9', linewidth=1.1, zorder=2)
    for col, method in enumerate(('recovery_R1', args.comparator)):
        label, color, marker = STYLES[method]
        endpoint_ax.scatter(rates[:, col], y, marker=marker, color=color, label=label, s=33, zorder=3)
    endpoint_ax.set(title='Strict success after training', xlabel='Success (%)', xlim=(0, 103),
                    xticks=(0, 25, 50, 75, 100), ylim=(len(y)-.55, -.55), yticks=y,
                    yticklabels=list(CONDITIONS.values()))

    point, lower, upper = effects.T
    shift_ax.axvline(0, color='#555b5e', linewidth=.75, zorder=2)
    shift_ax.hlines(y[1:], lower, upper, color='#344b59', linewidth=1.1, zorder=2)
    shift_ax.scatter(point, y[1:], color='#344b59', s=22, zorder=3)
    shift_ax.set(xlabel='From own nominal result (percentage points)')
    comparator = STYLES[args.comparator][0]
    shift_ax.set_title(f'R1 minus {comparator}\n95% paired bootstrap intervals', fontsize=11)
    shift_ax.tick_params(left=False)
    for axis in (endpoint_ax, shift_ax):
        axis.spines[['top', 'right', 'left']].set_visible(False)
        axis.grid(axis='x', color='#ccd0d3', linewidth=.6, alpha=.60)
        axis.set_axisbelow(True)
    endpoint_ax.tick_params(left=False)
    figure.suptitle('S02 cube grasp under disturbances', x=.16, y=.96, ha='left', fontsize=15)
    budget = report['online_budget']
    figure.text(.16, .873, f'{budget:,} interactions, {len(seeds)} training seeds, {cases} test cases per seed.', fontsize=9)
    handles, labels = endpoint_ax.get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', bbox_to_anchor=(.56, .02), ncols=2, fontsize=9, frameon=False)
    figure.subplots_adjust(left=.16, right=.971, top=.75, bottom=.22, wspace=.22)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, facecolor='white')
    plt.close(figure)


if __name__ == '__main__':
    main()
