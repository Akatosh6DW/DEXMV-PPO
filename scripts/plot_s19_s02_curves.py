"""Plot absolute and start-adjusted S02 held-out learning curves."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np


STYLES = {
    'recovery_R1': ('R1', '#8f341f', 'o'),
    'original': ('Original video residual', '#215166', 's'),
    'linear': ('Linear closing residual', '#507d36', 'v'),
    'guided': ('BC + PPO', '#705285', '^'),
    'unrefined': ('Unrefined video residual', '#a87932', 'D'),
    'pure': ('PPO', '#747775', 'x'),
}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--seed', nargs='+', default=('1001',), help='Matched training seeds to average')
    parser.add_argument('--arm', nargs='+', choices=tuple(STYLES), default=tuple(STYLES),
                        help='Methods to compare on the selected training seeds')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seed)) != len(args.seed):
        parser.error('Training seeds must be distinct.')
    if len(set(args.arm)) != len(args.arm):
        parser.error('Methods must be distinct.')
    data = json.loads(args.report.read_text())['independent_nominal_curves']
    points = {}
    steps = None
    for arm in args.arm:
        rates = []
        for seed in args.seed:
            row = data.get(arm, {}).get(seed)
            if row is None or not row['complete']:
                raise ValueError(f'Incomplete held-out curve for {arm}, seed {seed}')
            grid = np.asarray(sorted(map(int, row['counts'])))
            if steps is None:
                steps = grid
            np.testing.assert_array_equal(grid, steps)
            rates.append(np.array([row['counts'][str(step)] for step in steps])/row['cases'])
        points[arm] = np.mean(rates, axis=0)
    fig = plt.figure(figsize=(7.35, 6.6), layout='constrained')
    grid = fig.add_gridspec(3, 1, height_ratios=[.53, 1.65, 1])
    header = fig.add_subplot(grid[0])
    absolute = fig.add_subplot(grid[1])
    adjusted = fig.add_subplot(grid[2], sharex=absolute)
    for arm, rate in points.items():
        label, color, mark = STYLES[arm]
        absolute.plot(steps, rate*100, label=label, color=color, marker=mark, linewidth=1.65,
                      markersize=5)
        adjusted.plot(steps, (rate-rate[0])*100, label=label, color=color, marker=mark,
                      linewidth=1.65, markersize=5)
    absolute.axhline(75, color='#81817f', linewidth=1.0, linestyle=':', label='75% threshold')
    absolute.set_ylim(-3, 103)
    absolute.set_ylabel('Held-out success (%)')
    header.set_axis_off()
    title = (f'S02 nominal cube, training seed {args.seed[0]}' if len(args.seed) == 1 else
             f'S02 nominal cube, mean of {len(args.seed)} matched training seeds')
    header.text(0, .98, title, va='top',
                fontsize=13, transform=header.transAxes)
    handles, labels = absolute.get_legend_handles_labels()
    header.legend(handles, labels, loc='lower left', fontsize=8, frameon=False, ncols=2,
                  borderaxespad=0)
    absolute.tick_params(labelbottom=False)
    adjusted.axhline(0, color='#81817f', linewidth=.8, linestyle=':')
    adjusted.set_ylabel('Change from step 0 (pp)')
    adjusted.set_xlabel('Online PPO environment steps')
    adjusted.set_xticks(steps)
    adjusted.xaxis.set_major_formatter(FuncFormatter(lambda step, _: f'{step:,.0f}'))
    for ax in (absolute, adjusted):
        ax.grid(axis='y', linewidth=.6, alpha=.25)
        ax.spines[['top', 'right']].set_visible(False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for extension in ('.png', '.pdf'):
        fig.savefig(args.output.with_suffix(extension), dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    main()
