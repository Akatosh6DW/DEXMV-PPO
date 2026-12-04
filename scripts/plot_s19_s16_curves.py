"""Plot single-push success on the shared S16 checkpoint prefixes."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

from plot_s19_s02_curves import STYLES


SCHEDULES = {'open': 'Full-open training', 'curriculum': 'Curriculum'}
METRICS = {'matched_curves': ('-', 'Sustained post-push grasp'),
           'matched_continuous_hold_curves': ('--', 'Strict 30-second hold')}
METHODS = {'left': 'recovery_R1', 'right': 'original'}


def draw(report, output):
    series = {schedule: report['matched_curves'][f'{schedule}/r1_minus_original_reference/push960']
              for schedule in SCHEDULES}
    timeline = np.asarray(sorted({step for pair in series.values() for step in pair['steps']}))/1000
    figure, axes = plt.subplots(2, 2, figsize=(9.5, 6.8), sharex=True, sharey='row')
    for column, (schedule, title) in enumerate(SCHEDULES.items()):
        absolute, gain = axes[:, column]
        key = f'{schedule}/r1_minus_original_reference/push960'
        common = series[schedule]['steps']
        x = np.asarray(common)/1000
        for metric, (style, _) in METRICS.items():
            pair = report[metric][key]
            if pair['steps'] != common or pair['auc']['cases'] != len(report['seeds']):
                raise ValueError(f'S16 comparison lacks a common checkpoint population for {schedule}')
            for side, method in METHODS.items():
                _, color, marker = STYLES[method]
                rates = 100*np.asarray(pair[side]['rates'])
                options = dict(color=color, marker=marker, linestyle=style, markersize=4., linewidth=1.5)
                absolute.plot(x, rates, **options)
                gain.plot(x, rates-rates[0], **options)
        absolute.axhline(75, color='#777777', linewidth=.7, linestyle=':')
        gain.axhline(0, color='#777777', linewidth=.7, linestyle=':')
        absolute.set(title=title, ylim=(0,104))
        gain.set(xlabel='Online control steps (thousands)',
                 xticks=timeline, xticklabels=[f'{step:.2f}'.rstrip('0').rstrip('.') for step in timeline])
        for axis in (absolute, gain):
            axis.grid(axis='y', color='#e3e3e3', linewidth=.6)
            axis.spines[['top', 'right']].set_visible(False)
    axes[0, 0].set_ylabel('Held-out success (%)')
    axes[1, 0].set_ylabel('Change from step 0 (pp)')
    handles = [Line2D([], [], color=STYLES[method][1], marker=STYLES[method][2], label=STYLES[method][0])
               for method in METHODS.values()]
    handles.extend(Line2D([], [], color='#555555', linestyle=style, label=label)
                   for style, label in METRICS.values())
    figure.suptitle('S16 single-push grasping on matched held-out starts', x=.10, y=.96, ha='left')
    figure.text(.10, .90, f'9.6 N single push · {len(report["seeds"])} paired starts · one training seed',
                fontsize=9, color='#444444')
    figure.legend(handles=handles, frameon=False, ncols=2, loc='lower center', fontsize=9)
    figure.subplots_adjust(top=.81, bottom=.18, left=.10, right=.97, hspace=.23, wspace=.18)
    figure.savefig(output, facecolor='white')
    plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    draw(json.loads(args.report.read_text()), args.output)


if __name__ == '__main__':
    main()
