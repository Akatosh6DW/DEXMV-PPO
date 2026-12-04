"""Compare continuous grasp duration after zero-shot S03 shape transfer."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_s19_s02_curves import STYLES
from report_orca_suite import bootstrap_interval
from report_s19_s03_transfer import read_arm
from run_s19_early_cube import ARMS, CUBE, S03, digest, frozen, s03_runs


SHAPES = {'X_cuboid': 'Cuboid transfer', 'X_sphere': 'Sphere transfer'}
BUDGETS = (163_840, 655_360)
METHODS = ('recovery_R1', 'original', 'guided', 'pure')
CONTROL_DT = .05
HOLD_STEPS = np.arange(1, 601)
PLOT_SECONDS = (.05, .20, 1, 5, 15, 30)


def count_durations(rows):
    durations = np.asarray([row['longest_hold_sec'] for row in rows])
    ticks = np.rint(durations/CONTROL_DT).astype(int)
    if (ticks < 0).any():
        raise ValueError('Negative S03 episode hold time')
    np.testing.assert_allclose(ticks*CONTROL_DT, durations, rtol=0, atol=1e-8)
    histogram = np.bincount(ticks, minlength=HOLD_STEPS[-1]+1)
    counts = np.cumsum(histogram[::-1])[::-1][HOLD_STEPS]
    if counts[-1] != int((durations >= 30).sum()):
        raise ValueError('30-second duration disagrees with the original replay')
    if counts[0] != sum(row['acquisition_sec'] is not None for row in rows):
        raise ValueError('S03 duration and acquisition fields disagree')
    return counts


def compare_shape(condition, seeds, jobs, protocol_hash):
    panels = {step: {arm: {} for arm in METHODS} for step in BUDGETS}
    capped = {step: {arm: {} for arm in METHODS} for step in BUDGETS}
    common_resets = None
    for seed in seeds:
        root = CUBE/f's{seed}'
        for arm, directory, step, conditions, extra in s03_runs(jobs, seed):
            if extra or condition not in conditions or step not in BUDGETS:
                continue
            job = jobs[ARMS[arm], seed, condition, step]
            rows = {}
            scores, resets, weight = read_arm(root/directory, job, protocol_hash, run=root/arm, contact_rows=rows)
            if len(resets) != job['eval_count']:
                raise ValueError(f'Incomplete S03 shape panel for {seed}/{condition}/{arm}/{step}')
            if common_resets is None:
                common_resets = resets
            elif common_resets != resets:
                raise ValueError(f'S03 shape resets differ for {seed}/{condition}/{arm}/{step}')
            episodes = sorted(rows['evaluation'], key=lambda row: row['seed'])
            holds = count_durations(episodes)
            times = np.asarray([min(row['longest_hold_sec'], PLOT_SECONDS[-1]) for row in episodes])
            np.testing.assert_array_equal(times > 0, [row['acquisition_sec'] is not None for row in episodes])
            capped[step][arm][seed] = times
            panels[step][arm][seed] = dict(cases=len(resets), weight_sha256=weight,
                                           held=holds.tolist(), strict=sum(scores['evaluation'].values()))
        if any(seed not in rows for arms in panels.values() for rows in arms.values()):
            raise ValueError(f'Missing S03 shape replay for {seed}/{condition}')
    return panels, paired_duration_effects(capped, seeds)


def duration_components(mapped, comparator):
    mapped_grasp = mapped > 0
    comparator_grasp = comparator > 0
    return dict(both_acquired=np.where(mapped_grasp & comparator_grasp, mapped-comparator, 0.),
                only_recovery_acquired=np.where(~comparator_grasp, mapped, 0.),
                only_comparator_acquired=np.where(~mapped_grasp, -comparator, 0.))


def paired_duration_effects(capped, seeds):
    cohorts = {step: {arm: np.stack([rows[seed] for seed in seeds]) for arm, rows in arms.items()}
               for step, arms in capped.items()}

    def estimate(values):
        return dict(mean_seconds=float(values.mean()), crossed_bootstrap_95_seconds=bootstrap_interval(values))

    def summarize(delta, components):
        np.testing.assert_allclose(sum(components.values()), delta, rtol=0, atol=1e-12)
        return dict(difference=estimate(delta), contributions={key: estimate(value) for key, value in components.items()})

    effects = {}
    earlier, later = BUDGETS
    for arm in METHODS[1:]:
        components = {step: duration_components(data['recovery_R1'], data[arm]) for step, data in cohorts.items()}
        deltas = {step: data['recovery_R1']-data[arm] for step, data in cohorts.items()}
        effects[arm] = dict(
            differences_by_budget={step: summarize(deltas[step], components[step]) for step in BUDGETS},
            change_from_short_to_long=summarize(
                deltas[later]-deltas[earlier],
                {key: components[later][key]-components[earlier][key] for key in components[later]}))
    return dict(cap_seconds=PLOT_SECONDS[-1], common_initial_qpos=True,
                mean_seconds_by_budget={step: {arm: float(matrix.mean()) for arm, matrix in data.items()}
                                        for step, data in cohorts.items()}, recovery_vs_controls=effects)


def plot(output, by_shape, seeds):
    figure, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(8.8, 5.6))
    x = HOLD_STEPS*CONTROL_DT
    case_counts = set()
    for i, (shape, name) in enumerate(SHAPES.items()):
        for j, step in enumerate(BUDGETS):
            axis = axes[i, j]
            for arm in METHODS:
                label, color, marker = STYLES[arm]
                cases = list(by_shape[shape][step][arm].values())
                total = sum(row['cases'] for row in cases)
                case_counts.add(total)
                counts = np.sum([row['held'] for row in cases], axis=0)
                axis.plot(x, 100*counts/total, color=color, marker=marker, markevery=[0, 3, 19, 99, 299, 599],
                          markersize=3.5, label=label, linewidth=1.6)
            axis.set(xscale='log', xlim=(.045, 33), ylim=(-3, 103), yticks=(0, 25, 50, 75, 100))
            axis.set_xticks(PLOT_SECONDS, ['0.05', '0.2', '1', '5', '15', '30'])
            axis.spines[['top', 'right']].set_visible(False)
            axis.grid(linewidth=.55, alpha=.45)
            axis.set_title(f'{name} · {step:,} steps', loc='left', fontsize=10)
    if len(case_counts) != 1:
        raise ValueError('Shape comparisons have different sample sizes')
    cases = case_counts.pop()
    figure.suptitle('S03 grasp duration after shape transfer', x=.105, y=.97, ha='left', fontsize=14)
    figure.text(.105, .909, f'{len(seeds)} matched training seeds, {cases:,} independent test episodes per curve.', fontsize=9)
    figure.supylabel('Episodes held at least this long (%)', x=.012, fontsize=10)
    figure.supxlabel('Longest continuous hold (seconds)', y=.091, fontsize=10)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', bbox_to_anchor=(.53, .009), ncols=4, frameon=False, fontsize=8)
    figure.subplots_adjust(left=.105, right=.98, top=.84, bottom=.18, hspace=.34, wspace=.15)
    figure.savefig(output, facecolor='white')
    plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Output PDF path')
    parser.add_argument('--seed', type=int, nargs='+', required=True)
    args = parser.parse_args()
    _, jobs, study = frozen()
    if len(args.seed) != len(set(args.seed)) or not set(args.seed) <= set(study['training_seeds']):
        parser.error('Select distinct training seeds from the frozen S03 protocol')
    protocol_hash = digest(S03/'evaluation_protocol.json')
    audited = {shape: compare_shape(shape, args.seed, jobs, protocol_hash) for shape in SHAPES}
    data = {shape: panels for shape, (panels, _) in audited.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot(args.output, data, args.seed)
    payload = dict(evaluation_protocol_sha256=protocol_hash, training_seeds=args.seed, control_dt=CONTROL_DT,
                   hold_threshold_control_steps=HOLD_STEPS.tolist(), shapes=data,
                   paired_duration_effects={shape: effects for shape, (_, effects) in audited.items()})
    args.output.with_suffix('.json').write_text(json.dumps(payload, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
