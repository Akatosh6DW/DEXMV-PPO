"""Plot the original and R1 F01 curves and their independent test points."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from run_s19_guidance_history import read


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--fixed-budget', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    saved = read(args.report)
    fixed = read(args.fixed_budget) if args.fixed_budget else None
    if fixed is not None:
        binding = read(args.fixed_budget.with_name('protocol.json'))
        if (binding['train_seed'] != args.seed or not fixed['complete'] or not fixed['paired_qpos']
                or binding['steps'] != fixed['scheduled_steps']):
            raise ValueError('The fixed-budget evidence does not match the plotted training seed')
    ratios = [.33,1.45,1] + ([1.15] if fixed is not None else [])
    fig = plt.figure(figsize=(7.5,8.0 if fixed is not None else 6.1), layout='constrained')
    grid = fig.add_gridspec(len(ratios),1,height_ratios=ratios)
    header = fig.add_subplot(grid[0])
    training = fig.add_subplot(grid[1])
    independent = fig.add_subplot(grid[2], sharex=training)
    aligned = fig.add_subplot(grid[3], sharex=training) if fixed is not None else None
    header.set_axis_off()
    header.text(0,.98,f'F01 cube, training seed {args.seed}',fontsize=13,va='top',
                transform=header.transAxes)
    annotated = set()
    for arm,aligned_key,label,color,marker in (('bc','original','Original demonstration BC + PPO','#215166','s'),
                                               ('mapped_bc','recovery','R1 demonstration BC + PPO','#8f341f','o'),
                                               ('scratch','scratch','PPO','#636963','^')):
        name = f'{arm}_seed{args.seed}'
        if arm == 'scratch' and name not in saved:
            continue
        data = saved[name]
        rows = data['training']['rows']
        training.plot([r['step'] for r in rows], [100*r['success30'] for r in rows],
                      color=color,marker=marker,label=label,markersize=4,linewidth=1.5)
        confirm = data['training']['convergence_confirmed_step']
        if confirm is not None:
            training.axvline(confirm,color=color,alpha=.38,linestyle='--',linewidth=.9)
        for kind,result in data['heldout'].items():
            count = len(result['success30'])
            score = 100*result['successes']/count
            step = result['step']
            independent.scatter([step],[score],marker=marker,color=color,zorder=3)
            if (step, score) in annotated:
                continue
            annotated.add((step, score))
            y = 6 if score < 5 else -11
            near_end = step >= rows[-1]['step']-163840
            offset = (-6,y) if kind=='terminal' or near_end else (5,y)
            independent.annotate(f"{result['successes']}/{count}", (step,score),
                                 xytext=offset,textcoords='offset points',color=color,fontsize=8,
                                 ha='right' if offset[0] < 0 else 'left')
        if aligned is not None and aligned_key in fixed['points']['0']:
            steps = fixed['scheduled_steps']
            values = [100*fixed['points'][str(step)][aligned_key]/fixed['cases'] for step in steps]
            aligned.plot(steps,values,color=color,marker=marker,linewidth=1.1,markersize=4)
    training.axhline(80,color='#82817f',linestyle=':',linewidth=.9,label='80% threshold')
    handles,labels = training.get_legend_handles_labels()
    header.legend(handles,labels,loc='lower left',fontsize=8,frameon=False,ncols=2,borderaxespad=0)
    training.tick_params(labelbottom=False)
    training.set_ylabel('Development success (%)')
    independent.set_ylabel('Independent success (%)')
    bottom = independent
    if aligned is not None:
        independent.set_title('GPU replay at selected and final checkpoints',fontsize=9,loc='left')
        independent.tick_params(labelbottom=False)
        backend = binding['replay_backend'].upper()
        aligned.set_title(f'{backend} replay at matched steps, same 32 initial states',fontsize=9,loc='left')
        aligned.set_ylabel('Independent success (%)')
        bottom = aligned
    bottom.set_xlabel('Online PPO environment steps')
    bottom.set_xticks([0,327680,655360,983040,1310720])
    bottom.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:,.0f}'))
    axes = [training,independent] + ([aligned] if aligned is not None else [])
    for ax in axes:
        ax.set_ylim(-5,107)
        ax.set_yticks([0,25,50,75,100])
        ax.grid(axis='y',linewidth=.6,alpha=.25)
        ax.spines[['top','right']].set_visible(False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ('.png','.pdf'):
        fig.savefig(args.output.with_suffix(suffix),dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    main()
