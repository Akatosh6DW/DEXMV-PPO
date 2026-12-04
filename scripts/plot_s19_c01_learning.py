"""Plot the completed C01 curves from the verified same-GPU experiment."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


ARMS = {
    'recovery': ('R1 + residual PPO', '#0072B2', 'o'),
    'residual': ('Original reference + residual PPO', '#009E73', 's'),
    'bc': ('BC + PPO', '#CC79A7', '^'),
    'pure': ('PPO', '#D55E00', 'D'),
}
REWARDS = {'shaped': 'Shaped reward', 'hold_only': 'Hold-only reward'}


def matched_curves(report):
    if report['completed_arms'] != report['expected_arms'] or report['expected_arms'] != 40:
        raise ValueError('The full C01 comparison requires all 40 training arms')
    curves = {}
    for reward in REWARDS:
        groups = {item['control_arm']:item for item in report['same_backend_method_effects']
                  if item['reward'] == reward}
        if set(groups) != set(ARMS)-{'recovery'}:
            raise ValueError(f'Missing a same-GPU comparator for {reward}')
        reference = groups['residual']
        case_count = reference['cases_per_seed']
        steps = reference['steps']
        data = {'recovery': np.asarray(reference['counts_by_seed']['recovery'])}
        for arm, group in groups.items():
            if (group['steps'] != steps or group['seeds'] != [10, 11, 12, 13, 14]
                    or group['cases_per_seed'] != case_count
                    or group['mapped_init_std'] != reference['mapped_init_std']):
                raise ValueError(f'Unmatched C01 training seeds or budgets for {reward}/{arm}')
            np.testing.assert_array_equal(data['recovery'], group['counts_by_seed']['recovery'])
            data[arm] = np.asarray(group['counts_by_seed']['control'])
        if any(counts.shape != (5, 9) or ((counts < 0) | (counts > case_count)).any() for counts in data.values()):
            raise ValueError(f'Invalid C01 success counts for {reward}')
        curves[reward] = np.asarray(steps), {arm:counts.mean(axis=0)*100/case_count for arm,counts in data.items()}
    return curves


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('verified_report', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    curves = matched_curves(json.loads(args.verified_report.read_text())['C01'])
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.8), sharey=True)
    for axis, (reward, (steps, rates)) in zip(axes, curves.items(), strict=True):
        for arm, (label, color, marker) in ARMS.items():
            axis.plot(steps/1000, rates[arm], color=color, marker=marker, markersize=4.3,
                      linewidth=1.85, label=label)
        axis.axhline(75, linestyle='--', linewidth=1, color='#777777')
        axis.text(4, 77.5, '75% threshold', color='#555555', fontsize=8)
        axis.set(title=REWARDS[reward], xlabel='Online environment steps (thousands)', ylim=(0, 100))
        axis.grid(axis='y', alpha=.2)
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('30-second grasp success (%)')
    figure.suptitle('Orca 36 mm cube · C01 learning curves', x=.09, ha='left', fontsize=16)
    figure.text(.09, .91, 'Mean of five matched GPU training seeds · 16 development starts per seed', fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', ncol=2, frameon=False, fontsize=8.5)
    figure.subplots_adjust(left=.09, right=.98, bottom=.22, top=.81, wspace=.13)
    temporary = args.output.with_name(f'{args.output.stem}.tmp{args.output.suffix}')
    figure.savefig(temporary, dpi=180, facecolor='white')
    temporary.replace(args.output)
    plt.close(figure)


if __name__ == '__main__':
    main()
