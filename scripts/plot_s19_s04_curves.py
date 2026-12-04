"""Plot matched S04 held-out success, start-adjusted gains and time to confirmation."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_s19_s02_curves import STYLES as SHARED_STYLES


METHODS = ('recovery_R1', 'original', 'guided', 'pure')
TERMINAL_LABELS = ('R1', 'Original residual', 'BC + PPO', 'PPO')


def matched_counts(report):
    steps = report['online_steps']
    horizon = report['early_horizon']
    seeds = report['training_seeds']
    if steps != [0, 40960, 81920, 122880, horizon, 655360] or horizon != 163840:
        raise ValueError('S04 plot requires the fixed six-budget protocol')
    evidence = report['online_arms']
    matched = [seed for seed in seeds if all(
        set(evidence[method][str(seed)]['successes']) == {str(step) for step in steps}
        for method in METHODS)]
    if not matched:
        raise ValueError('S04 requires at least one fully matched training seed')
    cases = report['cases_per_checkpoint']
    rates = {}
    for method in METHODS:
        counts = np.asarray([[evidence[method][str(seed)]['successes'][str(step)] for step in steps]
                             for seed in matched])
        if ((counts < 0) | (counts > cases)).any():
            raise ValueError(f'Invalid held-out success count for {method}')
        rates[method] = counts*100/cases
    return np.asarray(steps), rates, matched


def early_curve(ax, x, values, color, label, marker):
    low, high = np.quantile(values, [.25,.75], axis=0)
    ax.fill_between(x,low,high,color=color,alpha=.12,linewidth=0.)
    ax.plot(x, values.mean(axis=0), color=color, marker=marker, label=label, markersize=5., linewidth=1.7)


def draw(report, path):
    steps, rates, matched = matched_counts(report)
    early = steps[:-1]/1000
    figure, ((absolute, gain), (confirmation, terminal)) = plt.subplots(2, 2, figsize=(10.8, 8.2))
    for index,method in enumerate(METHODS):
        label,color,marker = SHARED_STYLES[method]
        values = rates[method]
        early_curve(absolute, early, values[:,:-1], color, label, marker)
        early_curve(gain, early, values[:,:-1]-values[:,[0]], color, label, marker)
        endings = values[:,-1]
        terminal.scatter(endings, index+np.linspace(-.12,.12,len(matched)), color=color, s=18, alpha=.45)
        terminal.scatter(endings.mean(),index,marker=marker,color=color,s=50,zorder=3)
        times = [report['online_arms'][method][str(seed)]['early']['confirmation_step'] for seed in matched]
        confirmed = [sum(time is not None and time <= step for time in times) for step in steps[:-1]]
        confirmation.step(early, confirmed, where='post', color=color, linewidth=1.7)
        confirmation.plot(early, confirmed, color=color, marker=marker, linestyle='none', markersize=5.)
    absolute.axhline(75,color='#666666',linewidth=.9,linestyle='--')
    absolute.set(ylabel='Held-out strict success (%)',ylim=(-3,103))
    gain.axhline(0,color='#666666',linewidth=.9,linestyle='--')
    gain.set(ylabel='Change from step 0 (pp)')
    confirmation.set(ylabel='Training seeds confirmed', ylim=(-.45, len(matched)+.45),
                     yticks=range(0, len(matched)+1, 2))
    terminal.set(xlabel='Held-out strict success (%)',
                 xlim=(-4,104), yticks=range(len(METHODS)), yticklabels=TERMINAL_LABELS)
    terminal.invert_yaxis()
    terminal.grid(axis='x',color='#dddddd',linewidth=.6)
    terminal.tick_params(axis='y',labelsize=8)
    for axis in (absolute,gain,confirmation):
        axis.set(xticks=early, xticklabels=[f'{step:.0f}' for step in early],
                 xlabel='Online control steps (thousands)')
        axis.grid(axis='y',color='#dddddd',linewidth=.6)
    for axis,title in zip((absolute,gain,confirmation,terminal),
                          ('A   Early success', 'B   Change from initialization',
                           'C   Two-checkpoint confirmation at 75%', 'D   Success at 655,360 steps'),
                          strict=True):
        axis.spines[['top','right']].set_visible(False)
        axis.set_title(title,loc='left',fontweight='semibold',fontsize=11)
    figure.suptitle('S04 cube grasping on matched held-out starts',x=.10,y=.95,ha='left',fontsize=17)
    figure.text(.10,.905,
        f'{len(matched)}/{len(report["training_seeds"])} complete training seeds · '
        f'{report["cases_per_checkpoint"]} shared starts per checkpoint · bands show seed IQR',
        fontsize=9.5,color='#404040')
    handles, labels = absolute.get_legend_handles_labels()
    figure.legend(handles,labels,loc='lower center',ncols=4,frameon=False,fontsize=9,bbox_to_anchor=(.5,.018))
    figure.subplots_adjust(top=.84,bottom=.12,left=.10,right=.97,wspace=.40,hspace=.40)
    path.parent.mkdir(parents=True,exist_ok=True)
    figure.savefig(path,facecolor='white',dpi=180)
    plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('report',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    draw(json.loads(args.report.read_text()),args.output)


if __name__ == '__main__':
    main()
