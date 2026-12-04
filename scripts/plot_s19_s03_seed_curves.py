"""Plot the frozen S03 checkpoints for complete, matched training seeds."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from plot_s19_s02_curves import STYLES


TASKS = dict(B0_nominal='Nominal cube', B1_position='Position offset', B2_yaw='Yaw offset',
             B3_friction='Low friction', B4_mass='Double mass', B5_push='Single push',
             X_cuboid='Cuboid transfer', X_sphere='Sphere transfer')
ZERO = dict(recovery_R1='recovery_R1_zero', original='original_zero', guided='bc')
ARMS = (*ZERO, 'pure')
STEPS = (0, 163_840, 655_360)


def success_rates(panels, task, arm, *, online_only=False):
    points = [(step, ZERO[arm] if step == 0 else arm)
              for step in STEPS if step or (not online_only and arm in ZERO)]
    rates = []
    for step, label in points:
        result = panels[f'{task}/{step}']['arms'][label]
        if not result['complete'] or result['committed_cases'] != 200:
            raise ValueError(f'Incomplete S03 panel for {label}/{task}/{step}')
        rates.append(100 * result['successes']['evaluation'] / result['committed_cases'])
    return [step / 1000 for step, _ in points], rates


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', nargs='+', required=True)
    parser.add_argument('--online-only', action='store_true', help='Use the two shared online budgets')
    args = parser.parse_args()
    if len(set(args.seed)) != len(args.seed):
        parser.error('Choose distinct training seeds')
    seed_ids = set(map(int, args.seed))
    report = json.loads(args.report.read_text())
    data = [report['train_seeds'][seed] for seed in args.seed]
    series = {}
    for task in TASKS:
        for arm in ARMS:
            rows = [success_rates(panels, task, arm, online_only=args.online_only) for panels in data]
            steps = rows[0][0]
            means = [sum(values)/len(data) for values in zip(*(rates for _, rates in rows), strict=True)]
            series[task, arm] = steps, means
    if len(data) > 1:
        for task in TASKS:
            for step in STEPS[1:]:
                paired = report['crossed_training_seed_comparisons'].get(f'{task}/{step}', {})
                for control in ARMS[1:]:
                    proof = paired.get(control, {}).get('evaluation', {})
                    if not proof.get('exact_common_initial_qpos') or not seed_ids <= set(proof['training_seeds']):
                        raise ValueError(f'Unverified shared resets for {task}/{step}/{control}')
    figure, grid = plt.subplots(2, 4, sharex=True, sharey=True, figsize=(11.2, 5.8))
    xlim = (124, 686) if args.online_only else (-27, 686)
    xs = (163.84, 655.36) if args.online_only else (0, 163.84, 655.36)
    for axis, (task, title) in zip(grid.flat, TASKS.items(), strict=True):
        for arm in ARMS:
            label, color, marker = STYLES[arm]
            axis.plot(*series[task, arm], label=label, color=color, marker=marker, markersize=4, linewidth=1.5)
        axis.set_title(title, loc='left', fontsize=9.5, fontweight='semibold')
        axis.set(xlim=xlim, ylim=(-4, 104), xticks=xs,
                 xticklabels=[str(round(x)) for x in xs], yticks=(0, 25, 50, 75, 100))
        axis.grid(axis='y', linewidth=.6, alpha=.32)
        axis.spines[['top', 'right']].set_visible(False)
    figure.supylabel('Held-out strict success (%)', x=.018, fontsize=10)
    figure.supxlabel('Online PPO interactions (thousands)', y=.143, fontsize=10)
    seed_label = f'training seed {args.seed[0]}'
    if 1 < len(data) <= 4:
        seed_label = 'training seeds '+', '.join(args.seed)
    elif len(data) > 4:
        seed_label = f'{len(data)} training seeds'
    detail = '200 matched starts per panel.'
    if len(data) > 1:
        detail = 'Success rates averaged across training seeds. Each seed uses the same 200 initial states per condition.'
    if not args.online_only:
        detail += ' Step 0 uses reference alone or BC alone.'
    figure.suptitle(f'S03 condition sweep · {seed_label}', x=.075, y=.971, ha='left', fontsize=15)
    figure.text(.075, .904, detail, fontsize=9)
    handles, labels = grid.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', ncols=4, frameon=False, fontsize=8.5,
                  bbox_to_anchor=(.5, .012))
    figure.subplots_adjust(left=.075, right=.98, top=.825, bottom=.23, wspace=.21, hspace=.29)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, facecolor='white', dpi=180)
    plt.close(figure)


if __name__ == '__main__':
    main()
