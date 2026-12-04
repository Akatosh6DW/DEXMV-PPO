"""Plot S03 success rates under the four registered penetration tolerances."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from plot_s19_s03_seed_curves import ARMS, STEPS, STYLES, TASKS


def verified_series(report):
    tolerances = report['contact_tolerances_mm']
    panels = report['four_arm_contact_sensitivity']
    nominal = panels[f'B0_nominal/{STEPS[1]}']
    seeds = nominal['training_seeds']
    cases = nominal['cases_per_arm']
    primary = nominal['strict_tolerance_mm']
    if not seeds or cases != 200*len(seeds) or primary not in tolerances:
        raise ValueError('The S03 sensitivity analysis requires the registered held-out cohort')
    series = {}
    for budget in STEPS[1:]:
        for task in TASKS:
            key = f'{task}/{budget}'
            panel = panels[key]
            if (panel['training_seeds'] != seeds or panel['cases_per_arm'] != cases
                    or panel['strict_tolerance_mm'] != primary):
                raise ValueError(f'Different test cohort or primary tolerance at {key}')
            paired = report['crossed_training_seed_comparisons'][key]
            for control in ARMS[1:]:
                proof = paired[control]['evaluation']
                if not proof['exact_common_initial_qpos'] or not set(seeds) <= set(proof['training_seeds']):
                    raise ValueError(f'Unverified held-out reset pairing for {key}/{control}')
            for arm in ARMS:
                rates = [panel['successes_by_tolerance_mm'][str(tolerance)][arm] for tolerance in tolerances]
                rows = [report['train_seeds'][str(seed)][key]['arms'][arm] for seed in seeds]
                if (any(not row['complete'] or row['committed_cases'] != 200 for row in rows)
                        or not 0 <= min(rates) <= max(rates) <= cases or rates != sorted(rates)
                        or rates[tolerances.index(primary)] != sum(row['successes']['evaluation'] for row in rows)):
                    raise ValueError(f'Invalid tolerance scores for {key}/{arm}')
                series[budget, task, arm] = [100*count/cases for count in rates]
    return tolerances, primary, seeds, cases, series


def confirmation_by_tolerance(report, tolerances, seeds):
    """Count 75% crossings at the two available S03 online checkpoints."""
    stages = {(True, True): 'confirmed_at_long_budget',
              (True, False): 'short_only', (False, True): 'long_only', (False, False): 'neither'}
    results = {}
    for task in TASKS:
        methods = {}
        for arm in ARMS:
            grid = []
            for seed in seeds:
                panels = report['train_seeds'][str(seed)]
                grid.append([panels[f'{task}/{step}']['arms'][arm]['contact_quality']['evaluation']['thresholds']
                             for step in STEPS[1:]])
            methods[arm] = {}
            for index, tolerance in enumerate(tolerances):
                groups = {label: [] for label in stages.values()}
                for seed, checkpoints in zip(seeds, grid, strict=True):
                    scores = [point[index] for point in checkpoints]
                    if any(score['tolerance_mm'] != tolerance for score in scores):
                        raise ValueError(f'Misaligned tolerance at {task}/{arm}/{seed}')
                    group = stages[tuple(score['success_rate'] >= .75 for score in scores)]
                    groups[group].append(seed)
                methods[arm][tolerance] = groups
        results[task] = methods
    return dict(training_seeds=seeds, online_budgets=STEPS[1:], threshold=.75, conditions=results)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--confirmation-json', type=Path)
    args = parser.parse_args()
    source = args.report.read_bytes()
    report = json.loads(source)
    tolerances, primary, seeds, cases, series = verified_series(report)
    if args.confirmation_json:
        result = confirmation_by_tolerance(report, tolerances, seeds)
        result.update(source_sha256=sha256(source).hexdigest(),
                      evaluation_protocol_sha256=report['evaluation_protocol_sha256'], primary_tolerance_mm=primary)
        args.confirmation_json.parent.mkdir(parents=True, exist_ok=True)
        args.confirmation_json.write_text(json.dumps(result, indent=2)+'\n')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(args.output) as pdf:
        for budget in STEPS[1:]:
            fig, axes = plt.subplots(2, 4, sharex=True, sharey=True, figsize=(11.5, 5.7))
            for axis, (task, title) in zip(axes.flat, TASKS.items(), strict=True):
                axis.axvline(primary, color='#555555', linestyle=':', linewidth=1, zorder=1)
                for arm in ARMS:
                    label, color, marker = STYLES[arm]
                    axis.plot(tolerances, series[budget, task, arm], label=label,
                              color=color, marker=marker, markersize=4, linewidth=1.6)
                axis.set_title(title, loc='left', fontsize=10, fontweight='semibold')
                axis.set(xlim=(tolerances[0]-.15, tolerances[-1]+.15), ylim=(-4, 104),
                         xticks=tolerances, yticks=(0, 25, 50, 75, 100))
                axis.grid(axis='y', alpha=.24)
                axis.spines[['top', 'right']].set_visible(False)
            fig.suptitle(f'S03 contact sensitivity · {budget:,} online steps', x=.075, y=.97, ha='left', fontsize=15)
            fig.text(.075, .912, f'{len(seeds)} training seeds and {cases:,} paired cases per condition. '
                     f'The dotted line marks the frozen {primary} mm primary tolerance.', fontsize=9)
            fig.supylabel('Held-out success (%)', x=.013, fontsize=10)
            fig.supxlabel('Post-release penetration tolerance (mm)', y=.145, fontsize=10)
            handles, labels = axes.flat[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .020), ncols=4, frameon=False)
            fig.subplots_adjust(left=.075, right=.985, top=.83, bottom=.22, wspace=.20, hspace=.30)
            pdf.savefig(fig, facecolor='white')
            plt.close(fig)


if __name__ == '__main__':
    main()
