"""Plot matched independent S17 ball success over both PPO budgets."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from run_s19_guidance_history import read
from s17_formal_control import BASE_EVAL, BASE_STEPS, MATERIALS, PUSH_EVAL, PUSH_STEPS


COLORS = {'R1': '#9a3630', 'Original residual': '#204e69', 'BC + PPO': '#466642', 'PPO': '#5c525b'}
MARKERS = {'R1': 'o', 'Original residual': 's', 'BC + PPO': '^', 'PPO': 'D'}
CONTROLS = {'residual': 'Original residual', 'bc': 'BC + PPO', 'pure': 'PPO'}
LABELS = {'nominal': 'Normal delivery', 'single': 'Single-push recovery', 'compound': 'Compound-disturbance recovery'}


def point_counts(point, repeats):
    if any(repeat not in point['repeats'] for repeat in repeats):
        raise ValueError('Missing a registered checkpoint for a plotted training repeat')
    if repeats == point['repeats']:
        return point['counts']
    return {arm: sum(values[str(repeat)] for repeat in repeats)
            for arm, values in point['counts_by_repeat'].items()}


def curve_data(material, condition, repeats, base_only):
    if condition == 'compound' and not base_only:
        transitions = material['base_to_adapt'][condition]
        steps = [BASE_STEPS, BASE_STEPS+PUSH_STEPS]
        anchor = transitions['residual']
        for result in transitions.values():
            if result['repeats'] != repeats or result['cases'] != anchor['cases']:
                raise ValueError('Compound endpoints require the same paired trials as the learning curves')
        counts = {'R1': anchor['outcomes']['mapped']}
        counts.update({label: transitions[arm]['outcomes']['archived'] for arm, label in CONTROLS.items()})
        return steps, {label: [100*values[endpoint]/anchor['cases'] for endpoint in ('before', 'after')]
                       for label, values in counts.items()}
    base_steps = [BASE_STEPS] if condition == 'compound' else BASE_EVAL
    stages = [('base', base_steps)]
    steps = list(base_steps)
    if not base_only:
        stages.append(('adapt', PUSH_EVAL[1:]))
        steps.extend(BASE_STEPS+step for step in PUSH_EVAL if step)
    lines = {label: [] for label in COLORS}
    for stage, grid in stages:
        arms = material[stage]['conditions'][condition]['comparators']
        for step in grid:
            points = {arm: report['points'][str(step)] for arm, report in arms.items()}
            anchor = points['residual']
            selected = {arm: point_counts(point, repeats) for arm, point in points.items()}
            mapped = selected['residual']['mapped']
            for point in points.values():
                if point['cases_per_repeat'] != anchor['cases_per_repeat']:
                    raise ValueError('Every checkpoint must use one paired cohort and the same R1 outcomes')
            if any(count['mapped'] != mapped for count in selected.values()):
                raise ValueError('The R1 outcomes differ across paired benchmarks')
            count = len(repeats)*anchor['cases_per_repeat']
            lines['R1'].append(100*mapped/count)
            for arm, label in CONTROLS.items():
                lines[label].append(100*selected[arm]['archived']/count)
    return steps, lines


def plot_r01_learning(report, output):
    """Plot R01 direct and curriculum evaluations on their common reset set."""
    points = report['checkpoints']
    budgets = list(map(int, points))
    if not report['complete'] or budgets != [0, 72, 144, 216, 288]:
        raise ValueError('All five independent R01 budgets are required')
    count = len(report['case_ids'])
    with plt.rc_context({'font.size': 9, 'pdf.fonttype': 42}):
        fig, ax = plt.subplots(figsize=(5.65, 3.42), layout='constrained')
        for mode, label, color in (('recovery', 'R1', COLORS['R1']),
                                   ('original', 'Original reference', COLORS['Original residual'])):
            for family, style, marker in (('direct', '-', 'o'), ('course', '--', 's')):
                values = [100*row[mode][family]/count for row in points.values()]
                ax.plot(budgets, values, label=f'{label}, {family}', color=color, linestyle=style,
                        marker=marker, markersize=4, markerfacecolor='white' if family == 'course' else color,
                        linewidth=1.4)
        ax.set_title(f'S17 R01 soft ball · one training seed, {count} paired trials per point', loc='left', fontsize=10)
        ax.set(xlabel='Training rollouts', ylabel='Complete delivery (%)', xticks=budgets,
               yticks=[0, 25, 50, 75, 100], ylim=(-3, 103))
        ax.axhline(75, linewidth=.75, color='#777570', linestyle=':', zorder=0)
        ax.grid(axis='y', color='#e2e2e2', linewidth=.55)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(loc='lower right', frameon=False, ncols=2, fontsize=8)
        fig.savefig(output)
        plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--material', choices=MATERIALS, default='soft')
    parser.add_argument('--base-only', action='store_true')
    parser.add_argument('--r01-learning', action='store_true', help='Plot a paired R01 independent learning report')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.r01_learning:
        plot_r01_learning(read(args.report), args.output)
        return
    material = read(args.report)['materials'][args.material]
    repeats = set(material['base']['repeats'])
    if not args.base_only:
        repeats.intersection_update(material['adapt']['repeats'])
    repeats = sorted(repeats)
    if not repeats:
        raise ValueError('A complete paired cohort is required')
    base_point = material['base']['conditions']['nominal']['comparators']['residual']['points']['0']
    size = len(repeats)*base_point['cases_per_repeat']
    data = {condition:curve_data(material, condition, repeats, args.base_only) for condition in LABELS}
    coincident = all(lines['BC + PPO'] == lines['PPO'] for _, lines in data.values())
    with plt.rc_context({'font.size': 9, 'pdf.fonttype': 42}):
        fig = plt.figure(figsize=(8.7, 3.25), layout='constrained')
        grid = fig.add_gridspec(2, 3, height_ratios=(.44, 2.3))
        header = fig.add_subplot(grid[0, :])
        left = fig.add_subplot(grid[1, 0])
        axes = [left, *(fig.add_subplot(grid[1, index], sharey=left) for index in (1, 2))]
        header.set_axis_off()
        header.text(0., .97, f'S17 {args.material} ball · {len(repeats)} training repeats, {size} paired evaluations per point',
                    va='top', fontsize=10.5, transform=header.transAxes)
        for ax, (condition, label) in zip(axes, LABELS.items(), strict=True):
            steps, lines = data[condition]
            endpoint_only = condition == 'compound'
            for name, series in lines.items():
                if coincident and name == 'PPO':
                    continue
                merged = coincident and name == 'BC + PPO'
                legend = 'BC + PPO and PPO' if merged else name
                open_marker = merged or name == 'PPO'
                ax.plot(steps, series, label=legend, color=COLORS[name], marker=MARKERS[name],
                        markerfacecolor='white' if open_marker else COLORS[name],
                        linestyle='none' if endpoint_only else '-', linewidth=1.25,
                        markersize=3.2 if open_marker else 4, zorder=5 if open_marker else 4)
            ax.set_title(label, loc='left', fontsize=9.5)
            if endpoint_only:
                stage_labels = ['Base final'] if args.base_only else ['Base final', 'Adapted final']
                ax.set_xticks(steps, stage_labels)
                ax.set_xlim(min(steps)-16_000, max(steps)+16_000)
                ax.set_xlabel('Matched endpoint' if args.base_only else 'Matched endpoints')
            else:
                if not args.base_only:
                    ax.axvspan(BASE_STEPS, BASE_STEPS+PUSH_STEPS, color='#eeece2', zorder=0)
                ax.axhline(75, linewidth=.8, color='#777570', linestyle=':')
                ax.set_xticks([0, 81_920, BASE_STEPS] if args.base_only else [0, 81_920, BASE_STEPS, BASE_STEPS+PUSH_STEPS])
                ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value/1000:.0f}k' if value else '0'))
                ax.set_xlabel('Cumulative PPO steps')
            ax.set_ylim(-3, 103)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(axis='y', color='#e2e2e2', linewidth=.55)
            ax.spines[['top', 'right']].set_visible(False)
        left.set_ylabel('Independent success (%)')
        for other in axes[1:]:
            other.tick_params(labelleft=False)
        handles, labels = left.get_legend_handles_labels()
        header.legend(handles,labels,loc='lower left',frameon=False,ncols=4,borderaxespad=0.)
        if not args.base_only:
            header.text(1., 0., 'Shaded region · disturbance PPO', ha='right', va='bottom',
                        fontsize=8.5, color='#53534d', transform=header.transAxes)
        fig.savefig(args.output)
        plt.close(fig)


if __name__ == '__main__':
    main()
