"""Plot the BC and BC+PPO outcomes on S03's matched held-out resets."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_s19_s03_seed_curves import STEPS, TASKS


STAGES = {
    'success': ('Strict success', '#23785e'),
    'final': ('Invalid final frame', '#956796'),
    'contact': ('Contact limits exceeded', '#5388a5'),
    'short_hold': ('Grasped, held under 30 s', '#e1ad60'),
    'no_grasp': ('Never grasped', '#d9dbde'),
}
CONTACT_FAILURES = ('forbidden_contact', 'penetration_over_3mm', 'forbidden_contact_and_penetration')


def counts_for_panel(data):
    expected = data['expected_cases']
    if not data['complete'] or data['committed_cases'] != expected:
        raise ValueError('Missing complete held-out BC evidence')
    outcomes = data['contact_quality']['evaluation']
    counts = outcomes['strict_score_outcomes']
    if (sum(counts.values()) != expected
            or set(counts)-{'success', 'invalid_final_frame', 'hold_under_30s', *CONTACT_FAILURES}):
        raise ValueError('Unexpected strict outcome categories')
    no_grasp = expected - outcomes['grasp']['acquired']
    short_hold = counts.get('hold_under_30s', 0) - no_grasp
    if not 0 <= no_grasp <= expected or short_hold < 0 or counts.get('success', 0) != data['successes']['evaluation']:
        raise ValueError('Grasp diagnostics disagree with the strict outcome counts')
    return dict(success=counts.get('success', 0), final=counts.get('invalid_final_frame', 0),
                contact=sum(counts.get(key, 0) for key in CONTACT_FAILURES), short_hold=short_hold, no_grasp=no_grasp)


def condition_counts(report, condition, seeds):
    spans = report['crossed_within_arm_budget_changes'][condition]
    for budget in STEPS[1:]:
        proof = spans[f'0/{budget}']['guided']
        if not proof['exact_common_initial_qpos'] or not set(seeds) <= set(proof['training_seeds']):
            raise ValueError(f'Unverified BC checkpoint pairing for {condition}/{budget}')
    points = []
    for budget in STEPS:
        arm = 'bc' if budget == 0 else 'guided'
        counts = Counter()
        for seed in seeds:
            data = report['train_seeds'][str(seed)][f'{condition}/{budget}']['arms'][arm]
            counts.update(counts_for_panel(data))
        points.append(counts)
    totals = {sum(point.values()) for point in points}
    if len(totals) != 1:
        raise ValueError(f'Mismatched test populations for {condition}')
    return totals.pop(), points


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, nargs='+', required=True)
    args = parser.parse_args()
    if len(args.seed) != len(set(args.seed)):
        parser.error('Training seeds must be distinct')
    report = json.loads(args.report.read_text())

    fig, grid = plt.subplots(2, 4, sharex=True, sharey=True, figsize=(11.7, 6.2))
    x = np.arange(len(STEPS))
    for axis, (condition, title) in zip(grid.flat, TASKS.items(), strict=True):
        count, points = condition_counts(report, condition, args.seed)
        bottom = np.zeros(len(STEPS))
        for stage, (label, color) in STAGES.items():
            values = np.asarray([point[stage] for point in points])*100/count
            axis.bar(x, values, width=.68, bottom=bottom, label=label, color=color, zorder=3)
            bottom += values
        for column, row in zip(x, points, strict=True):
            success = row['success']*100/count
            if success >= 10:
                axis.text(column, success/2, f'{success:.0f}%', color='white', fontsize=8, ha='center', va='center')
        axis.set_title(title, loc='left', fontsize=10, fontweight='semibold')
        axis.set(ylim=(0, 100), yticks=(0, 25, 50, 75, 100), xticks=x,
                 xticklabels=('0', '163,840', '655,360'))
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', linewidth=.55, alpha=.4)

    fig.suptitle('S03 · What changes after BC initialization', x=.074, y=.972, ha='left', fontsize=15)
    fig.text(.074, .912, f'{len(args.seed)} training seeds. The same held-out initial states are used at each checkpoint.', fontsize=9)
    fig.supylabel('Share of held-out episodes (%)', x=.012, fontsize=10)
    fig.supxlabel('Online PPO interactions', y=.14, fontsize=10)
    handles, labels = grid[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .019), ncols=5, fontsize=8, frameon=False)
    fig.subplots_adjust(left=.075, right=.985, top=.83, bottom=.22, wspace=.20, hspace=.29)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
