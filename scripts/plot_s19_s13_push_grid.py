"""Plot the paired S13 E1 push replays at every registered force."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from report_s19_s13_e1 import EXTENSIONS, SEEDS


METRICS = ('episode_success', 'post_event_success')
METHODS = {'historical': ('Original residual', '#215166', 's'), 'rerun': ('R1', '#8f341f', 'o')}


def read_grid(directory):
    scores = defaultdict(lambda: defaultdict(int))
    populations = defaultdict(set)
    incomplete = set()
    for stage in ('E1', *EXTENSIONS):
        report = json.loads((directory/stage/'paired_calibration.json').read_text())
        seeds = set(report.get('grid', {}).get('seeds', SEEDS))
        if report['cases_per_group'] != len(seeds):
            raise ValueError(f'S13 calibration population differs in {stage}')
        for group in report['groups']['disturbance']:
            label = group['disturbance_id']
            if not label.startswith('push_'):
                continue
            key = group['task'], float(label.removeprefix('push_'))
            if populations[key] & seeds:
                raise ValueError(f'Reused seeds at the same force in {key}')
            populations[key].update(seeds)
            for method in METHODS:
                if group['trace_checks'][method]['full_force_window'] != len(seeds):
                    incomplete.add(key)
                for metric in METRICS:
                    scores[key][metric, method] += group['outcomes'][metric][method]
    return scores, populations, incomplete


def plot(directory, output):
    scores, populations, incomplete = read_grid(directory)
    fig, axes = plt.subplots(2, 2, sharey=True, figsize=(9.0, 5.45))
    for index, (task, label) in enumerate((('S07', 'Three-finger cylinder'), ('S08', 'Wrap grasp cylinder'))):
        keys = sorted(key for key in scores if key[0] == task)
        ticks = [f'{key[1]:g}{"*" if key in incomplete else ""}\n{len(populations[key])}' for key in keys]
        for column, metric in enumerate(METRICS):
            ax = axes[index, column]
            for method, (name, color, marker) in METHODS.items():
                rate = [100*scores[key][metric, method]/len(populations[key]) for key in keys]
                ax.plot(range(len(keys)), rate, marker=marker, color=color, linewidth=1.25, label=name)
            ax.set(ylim=(-5, 105), yticks=[0, 25, 50, 75, 100],
                   xticks=range(len(keys)), xticklabels=ticks)
            ax.spines[['right', 'top']].set_visible(False)
            ax.grid(axis='y', alpha=.24)
            ax.tick_params(axis='x', labelsize=8)
            if index == 0:
                ax.set_title(('Full-episode strict success', 'Short-window recovery')[column])
            if column == 0:
                ax.set_ylabel(f'{label}\nSuccess (%)')
            if index == 1:
                ax.set_xlabel('Registered push (N) and number of cases')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=2, loc='upper right', bbox_to_anchor=(.98, .994), frameon=False)
    fig.suptitle('S13 matched cylinder push calibration', x=.09, y=.975, ha='left')
    fig.text(.09, .015, '* At least one episode ended before the full push window. Development cases.', fontsize=8)
    fig.subplots_adjust(left=.12, right=.98, top=.86, bottom=.16, wspace=.17, hspace=.42)
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('report_directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot(args.report_directory, args.output)


if __name__ == '__main__':
    main()
