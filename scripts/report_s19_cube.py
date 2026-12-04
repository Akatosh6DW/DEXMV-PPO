"""Audit shared cube checkpoints and summarize matched convergence."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np


ARMS = ('pure', 'guided', 'original', 'recovery_R1')
DISPLAY = {'pure': 'PPO', 'guided': 'BC + PPO', 'original': 'Original reference + PPO',
           'recovery_R1': 'Recovery mapping + PPO'}
S04_STEPS = (0, 40_960, 81_920, 122_880, 163_840)


def episode_outcomes(episodes):
    """Apply the official duration and terminal checks before contact quality."""
    long_hold = np.array([row['longest_hold_sec'] >= 30. for row in episodes])
    final = np.array([row['final_valid'] for row in episodes])
    forbidden = np.array([row['substep_forbidden'] for row in episodes])
    penetration = np.array([row['post_release_penetration_m'] > .003 for row in episodes])
    np.testing.assert_array_equal(long_hold & final, [row['success30'] for row in episodes])
    outcomes = np.select(
        [~long_hold, ~final, forbidden & penetration, forbidden, penetration],
        ['hold_under_30s', 'invalid_final_frame', 'forbidden_contact_and_penetration',
         'forbidden_contact', 'penetration_over_3mm'], default='success')
    np.testing.assert_array_equal(outcomes == 'success', [row['clean_success30'] for row in episodes])
    return outcomes


def load_curve(path, horizon):
    with (path / 'metrics.csv').open() as stream:
        rows = [row for row in csv.DictReader(stream) if int(row['step']) <= horizon]
    steps = np.array([int(row['step']) for row in rows])
    if not len(steps) or steps[0] or steps[-1] != horizon or (np.diff(steps) <= 0).any():
        raise ValueError(f'Incomplete or invalid checkpoint series through {horizon}: {path}')
    clean = np.array([float(row['clean_success30']) for row in rows])
    if not ((clean >= 0) & (clean <= 1)).all():
        raise ValueError(f'Invalid success rate: {path}')
    for step in steps:
        checkpoint = path / f'step_{step:09d}'
        trials = json.loads((checkpoint / 'episodes.json').read_text())
        measured = np.mean([r['clean_success30'] for r in trials])
        if not np.isclose(clean[steps == step][0], measured) or not (checkpoint/'params.pkl').stat().st_size:
            raise ValueError(f'Checkpoint rate or weights do not match {checkpoint}')
    return steps, clean


def convergence(steps, scores, threshold):
    passed = scores >= threshold
    first_pass = np.flatnonzero(passed)
    confirmed = np.flatnonzero(passed[:-1] & passed[1:])
    # Require two checkpoints and include every subsequent checkpoint through the budget.
    passes_through_end = np.logical_and.accumulate(passed[::-1])[::-1]
    confirmed_through_end = np.flatnonzero(passes_through_end[:-1])
    onset = int(steps[confirmed[0]]) if len(confirmed) else None
    best = int(scores.argmax())
    return dict(first=float(scores[0]), last=float(scores[-1]), max=float(scores[best]),
                best_step=int(steps[best]), first_confirmed_step=onset,
                first_threshold_step=int(steps[first_pass[0]]) if len(first_pass) else None,
                sustained_onset_step=onset,
                confirmation_step=int(steps[confirmed[0]+1]) if len(confirmed) else None,
                first_step_sustained_to_end=int(steps[confirmed_through_end[0]]) if len(confirmed_through_end) else None,
                confirmation_step_sustained_to_end=(int(steps[confirmed_through_end[0]+1])
                                                    if len(confirmed_through_end) else None),
                n_checkpoints=len(steps), auc=float(np.trapezoid(scores, steps)/steps[-1]))


def heldout(path, step, benchmark):
    episodes = json.loads((path / f'{benchmark}_step_{step:09d}.json').read_text())
    by_seed = {episode['seed']: float(episode['clean_success30']) for episode in episodes}
    if len(by_seed) != len(episodes):
        raise ValueError(f'Duplicate held-out seeds: {path}')
    return by_seed


def paired(left, right):
    if left.keys() != right.keys():
        raise ValueError('Cannot pair different held-out populations')
    delta = np.asarray([left[seed]-right[seed] for seed in sorted(left)])
    rng = np.random.default_rng(9410)
    intervals = np.quantile(rng.choice(delta, size=(10_000, len(delta))).mean(axis=1), [.025, .975])
    return dict(cases=len(delta), net_difference=float(delta.mean()), gained=int((delta > 0).sum()),
                lost=int((delta < 0).sum()), case_bootstrap_95=intervals.tolist())


def heldout_curves(root, threshold):
    score_by_arm = {}
    details = {}
    for arm in ARMS:
        short = root/f'heldout_{arm}_S04'
        long = root/f'heldout_{arm}_S04_long'
        if not (short/'complete.json').exists() or not (long/'complete.json').exists():
            continue
        scores = {step: heldout(short if step in (0, 163_840) else long, step, 'B0_nominal')
                  for step in (*S04_STEPS, 655_360)}
        populations = [set(cases) for cases in scores.values()]
        if any(keys != populations[0] for keys in populations):
            raise ValueError('Different held-out resets across checkpoints')
        curve = np.asarray([np.mean(list(scores[step].values())) for step in S04_STEPS])
        details[arm] = dict(n=len(populations[0]), scores={step: float(np.mean(list(values.values())))
            for step, values in scores.items()}, early=convergence(np.asarray(S04_STEPS), curve, threshold))
        score_by_arm[arm] = scores
    if 'original' in score_by_arm and 'recovery_R1' in score_by_arm:
        details['paired_recovery_vs_original'] = {step: paired(score_by_arm['recovery_R1'][step],
                    score_by_arm['original'][step]) for step in (*S04_STEPS, 655_360)}
    return details


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='One paired training seed directory')
    parser.add_argument('--horizon', type=int, required=True)
    parser.add_argument('--threshold', type=float, default=.75)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.horizon <= 0 or not 0 < args.threshold <= 1:
        parser.error('Need positive online horizon and threshold in (0, 1]')
    curves = {method: load_curve(args.root/method, args.horizon) for method in ARMS}
    for steps, _ in curves.values():
        np.testing.assert_array_equal(steps, curves['original'][0])
    result = dict(training_seed=int(args.root.name.removeprefix('s')), horizon=args.horizon,
                  threshold=args.threshold, development={m: convergence(*c, args.threshold) for m, c in curves.items()})
    s04_step = min(163_840, args.horizon)
    heldout_paths = {method: args.root/f'heldout_{method}_S04' for method in ARMS}
    if s04_step == 163_840 and all((p/'complete.json').exists() for p in heldout_paths.values()):
        ready = {method: {step: heldout(path, step, 'B0_nominal') for step in (0, s04_step)}
                 for method, path in heldout_paths.items()}
        result['heldout_s04'] = {
            method: {step: dict(successes=int(sum(scores.values())), cases=len(scores))
                     for step, scores in outcomes.items()}
            for method, outcomes in ready.items()
        }
        result['pair_recovery_vs_original'] = {step: paired(ready['recovery_R1'][step], ready['original'][step])
                                               for step in (0, s04_step)}
        result['heldout_s04_convergence'] = heldout_curves(args.root, args.threshold)
    path_left, path_right = (args.root/'heldout_B3_recovery', args.root/'heldout_B3_nominal')
    if (path_left/'complete.json').exists() and (path_right/'complete.json').exists():
        result['b3_same_ppo_different_mapping'] = {}
        for step in (0, 163_840):
            left, right = heldout(path_left, step, 'B3_friction'), heldout(path_right, step, 'B3_friction')
            result['b3_same_ppo_different_mapping'][step] = dict(
                recovery_successes=int(sum(left.values())), nominal_successes=int(sum(right.values())),
                **paired(left, right))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'results.json').write_text(json.dumps(result, indent=2) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout='constrained')
    for name, (steps, score) in curves.items():
        ax.plot(steps/1000, 100*score, marker='o', ms=3, label=DISPLAY[name])
    ax.axhline(100*args.threshold, linewidth=.8, color='.35', linestyle='--')
    ax.set(xlabel='Online environment steps (thousands)', ylabel='Clean cube grasp success (%)', ylim=(-3, 103),
           title=f'Orca cube, development resets, training seed {result["training_seed"]}')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.16), ncols=2, frameon=False)
    fig.savefig(args.output/'convergence.png', dpi=180)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
