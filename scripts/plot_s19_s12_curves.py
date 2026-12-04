"""Plot S12's verified common nominal checkpoints for a training seed."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_s19_s02_curves import STYLES


METHODS = {'recovery_R1': 'recovery_R1', 'residual': 'original', 'guided': 'guided', 'ppo': 'pure'}


def common_panels(report, seed, methods=tuple(METHODS)):
    if 'matched_test_seeds' in report:
        return prefix_panels(report, seed, methods)
    panels = report['panels']
    steps = []
    points = {method: [] for method in methods}
    for step in report['online_steps']:
        keys = {method: f'nominal/{step}/{method}_s{seed}' for method in methods}
        if any(key not in panels for key in keys.values()):
            break
        steps.append(step)
        for method, key in keys.items():
            points[method].append(panels[key])
    if len(steps) < 2 or steps[0] != 0 or len({row['count'] for rows in points.values() for row in rows}) != 1:
        raise ValueError('A common verified checkpoint sequence with matching population sizes is required')
    return steps, points


def prefix_panels(report, seed, methods):
    cases = report['matched_test_seeds']
    steps = report['online_steps']
    if (report['training_seed'] != seed or report['condition'] != 'nominal'
            or not 0 < len(cases) <= report['expected_test_seeds'] or len(set(cases)) != len(cases)
            or len(steps) < 2 or steps[0] != 0 or steps != sorted(set(steps))):
        raise ValueError('The S12 prefix must identify an ordered checkpoint grid and distinct matched cases')
    panels = {}
    for method in methods:
        values = report['counts'][f'{method}_s{seed}']
        if len(values['strict']) != len(steps) or len(values['physical']) != len(steps):
            raise ValueError(f'Missing S12 prefix counts for {method}')
        panels[method] = []
        for strict, physical in zip(values['strict'], values['physical'], strict=True):
            if type(strict) is not int or type(physical) is not int or not 0 <= strict <= physical <= len(cases):
                raise ValueError(f'Invalid strict or physical case counts for {method}')
            panels[method].append(dict(count=len(cases), strict=strict, physical=physical))
    return steps, panels


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--methods', nargs='+', choices=tuple(METHODS))
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    methods = args.methods
    if methods is None:
        methods = ([method for method in METHODS if f'{method}_s{args.seed}' in report['counts']]
                   if 'matched_test_seeds' in report else tuple(METHODS))
    if len(methods) < 2 or len(methods) != len(set(methods)):
        parser.error('--methods requires at least two distinct methods')
    steps, points = common_panels(report, args.seed, methods)
    cases = next(iter(points.values()))[0]['count']
    x = np.asarray(steps)/1000

    fig, (strict_ax, physical_ax, gain_ax) = plt.subplots(1, 3, figsize=(11.2, 4.05))
    for method, rows in points.items():
        label, color, marker = STYLES[METHODS[method]]
        strict = np.asarray([row['strict'] for row in rows])*100/cases
        physical = np.asarray([row['physical'] for row in rows])*100/cases
        for axis, values in ((strict_ax, strict), (physical_ax, physical), (gain_ax, strict-strict[0])):
            axis.plot(x, values, label=label, color=color, marker=marker, linewidth=1.6, markersize=5)
    for axis, title, ylabel in (
        (strict_ax, 'Strict success', 'Success (%)'),
        (physical_ax, 'Physical hold', 'Physical hold (%)'),
        (gain_ax, 'Change from step 0', 'Percentage points'),
    ):
        axis.set_title(title, loc='left', fontsize=10, fontweight='semibold')
        axis.set(ylabel=ylabel, xticks=x, xticklabels=[f'{step:g}' for step in x])
        axis.spines[['top', 'right']].set_visible(False)
        axis.grid(axis='y', linewidth=.55, alpha=.4)
    for axis in (strict_ax, physical_ax):
        axis.set(ylim=(-4, 104), yticks=(0, 25, 50, 75, 100))
    gain_ax.axhline(0, color='#222222', linewidth=.65, alpha=.7)
    grasping = [rows for method, rows in points.items() if method != 'ppo']
    if len(grasping) >= 2 and all(row['physical'] == cases for rows in grasping for row in rows):
        physical_ax.text(.5, .86, 'Reference-initialized curves overlap at 100%',
                         transform=physical_ax.transAxes, ha='center', fontsize=7.5)

    fig.suptitle('S12 soft-cylinder grasp', x=.075, y=.96, ha='left', fontsize=15)
    population = f'{cases} of {report["expected_test_seeds"]}' if report.get('expected_test_seeds', cases) > cases else str(cases)
    fig.text(.075, .88, f'Training seed {args.seed}. {population} matched held-out initial states per checkpoint.', fontsize=9)
    fig.supxlabel('Online PPO interactions (thousands)', y=.16, fontsize=10)
    handles, labels = strict_ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .015), ncols=len(labels),
               fontsize=8.5, frameon=False)
    fig.subplots_adjust(left=.075, right=.98, top=.76, bottom=.26, wspace=.39)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
