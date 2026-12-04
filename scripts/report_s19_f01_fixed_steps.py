"""Audit the matched F01 physical replays and summarize them across training seeds."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from report_orca_suite import bootstrap_interval
from report_s19_cube import convergence, paired
from report_s19_f01_progress import THRESHOLD
from run_s19_f01_dataset import F01
from run_s19_guidance_history import digest, read, save


ARMS = {'original': 'bc', 'recovery': 'mapped_bc', 'scratch': 'scratch'}
STEPS = (0, 81920, 163840, 491520, 573440, 1310720)


def verified_replay(panel, run, step, seeds):
    directory = panel/f'step_{step:09d}'
    result = read(directory/'episodes.json')
    if (result['seeds'] != seeds
            or result['checkpoint_sha256'] != digest(run/directory.name/'params.pkl')):
        raise ValueError(f'Unbound replay panel at {directory}')
    with np.load(directory/'traces.npz', allow_pickle=False) as trace:
        valid = (trace['alive'] & np.isfinite(trace['qpos']).all(-1) & np.isfinite(trace['qvel']).all(-1)
                 & (trace['released'] > 0) & (trace['forbidden'] == 0) & (trace['thumb'] > 0)
                 & (trace['contacts'] >= 2) & (trace['cube_z'] > trace['spawn_z']-.01))
        if valid.shape != (len(seeds), 800) or not np.isfinite(trace['initial_qpos']).all():
            raise ValueError(f'Unexpected native trace at {directory}')
        current = best = np.zeros(len(seeds), dtype=int)
        for frame in valid.T:
            current = np.where(frame, current+1, 0)
            best = np.maximum(best, current)
        np.testing.assert_allclose(best*.05, trace['hold'].max(axis=1), rtol=0, atol=1e-4)
        anchor = trace['initial_qpos']
    successes = best >= 600
    np.testing.assert_allclose(best*.05, result['hold_sec'], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(successes, result['success30'])
    return successes, anchor


def audit(root, seed, seeds, anchor):
    directory = root/f'same_budget_s{seed}_all'
    if not (directory/'comparison.json').is_file():
        return {}, anchor
    comparison = read(directory/'comparison.json')
    binding = read(directory/'protocol.json')
    expected = dict(train_seed=seed, steps=list(STEPS), seeds=seeds, arms=list(ARMS),
                    replay_backend='cpu', training_backend='gpu',
                    matrix_sha256=digest(root/'matrix/protocol.json'),
                    env_sha256=digest(F01/f'bc_seed{seed}'/'env_config.json'))
    if (any(binding[k] != v for k,v in expected.items()) or not comparison['paired_qpos']
            or comparison['cases'] != len(seeds) or comparison['scheduled_steps'] != list(STEPS)):
        raise ValueError(f'F01 replays use different parameters at {directory}')
    cached = directory
    if 'source_protocol_sha256' in binding:
        cached = root/f'same_budget_s{seed}'
        if (binding['source_protocol_sha256'] != digest(cached/'protocol.json')
                or binding['source_report_sha256'] != digest(cached/'comparison.json')):
            raise ValueError('A cached two-arm F01 replay source has changed')
    points = comparison['points']
    if (tuple(map(int,points)) != STEPS[:len(points)]
            or comparison['complete'] != (len(points) == len(STEPS))):
        raise ValueError(f'F01 replay has missing or extra checkpoint records at {directory}')
    verified = {}
    for step_text, counts in points.items():
        step = int(step_text)
        scores = {}
        for arm, run_prefix in ARMS.items():
            panel = directory if arm == 'scratch' else cached
            run = root/'matrix'/f'{run_prefix}_seed{seed}'
            success, initial = verified_replay(panel/arm,run,step,seeds)
            if anchor is None:
                anchor = initial
            np.testing.assert_array_equal(initial, anchor)
            if int(success.sum()) != counts[arm]:
                raise ValueError(f'F01 success count differs from the native record at {run}/{step}')
            scores[arm] = success.astype(float)
        for control, field in (('original','paired'), ('scratch','recovery_vs_scratch')):
            by_case = lambda values: dict(zip(seeds,values.tolist(),strict=True))
            if counts[field] != paired(by_case(scores['recovery']), by_case(scores[control])):
                raise ValueError(f'F01 episode pairing differs at {directory}/{step}')
        verified[step] = scores
    return verified, anchor


def comparison(panels, step, control, complete_seeds):
    seeds = sorted(seed for seed, data in panels.items() if step in data)
    if not seeds:
        return None
    paired_cases = {seed: panels[seed][step]['recovery']-panels[seed][step][control] for seed in seeds}
    measured = np.stack(list(paired_cases.values()))
    eligible = [paired_cases[seed] for seed in complete_seeds]
    return dict(samples=seeds, mean_difference=float(measured.mean()),
                completed_seed_mean_difference=float(np.mean(eligible)) if eligible else None,
                completed_seed_crossed_bootstrap_95=bootstrap_interval(np.stack(eligible)) if len(eligible)>1 else None)


def heldout_convergence(panels, complete_seeds):
    if not complete_seeds:
        return {}
    steps = np.asarray(STEPS)
    scores = {arm: np.stack([[panels[seed][step][arm] for step in STEPS] for seed in complete_seeds])
              for arm in ARMS}
    curves = {arm: {seed: convergence(steps, cases.mean(axis=1), THRESHOLD)
                    for seed, cases in zip(complete_seeds, stack, strict=True)} for arm, stack in scores.items()}
    horizon = STEPS[-1]
    confirmed = {arm: [rows[seed]['confirmation_step'] for seed in complete_seeds] for arm, rows in curves.items()}
    restricted = {arm: np.asarray([horizon if step is None else step for step in times])
                  for arm, times in confirmed.items()}
    rng = np.random.default_rng(9410)
    sampled_seeds = rng.integers(len(complete_seeds), size=(10000, len(complete_seeds)))
    relative = {}
    for control in ('original', 'scratch'):
        step_difference = restricted['recovery']-restricted[control]
        case_difference = scores['recovery']-scores[control]
        area = np.trapezoid(case_difference, steps, axis=1)/horizon
        adjusted = area-case_difference[:,0]
        relative[control] = dict(restricted_confirmation_difference_steps=float(step_difference.mean()),
            confirmation_seed_bootstrap_95=np.quantile(step_difference[sampled_seeds].mean(axis=1), [.025,.975]).tolist()
                if len(complete_seeds)>1 else None,
            auc_difference=float(area.mean()), auc_difference_above_initial=float(adjusted.mean()),
            auc_above_initial_crossed_bootstrap_95=bootstrap_interval(adjusted) if len(complete_seeds)>1 else None)
    return dict(threshold=THRESHOLD, horizon=horizon, training_seeds=complete_seeds, by_seed=curves,
                confirmed_count={arm: sum(step is not None for step in times) for arm, times in confirmed.items()},
                restricted_mean_confirmation_steps={arm: float(values.mean()) for arm, values in restricted.items()},
                recovery_vs_controls=relative)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = read(F01/'manifest.json')
    heldout = manifest['heldout_seeds']
    panels, anchor = {}, None
    for seed in manifest['training_seeds']:
        panels[seed], anchor = audit(args.root,seed,heldout,anchor)
    finished = [seed for seed,points in panels.items() if tuple(points) == STEPS]
    steps = {step: {control: comparison(panels,step,control,finished) for control in ('original','scratch')}
             for step in STEPS}
    counts = {seed: {step: {arm: int(values.sum()) for arm,values in scores.items()}
                     for step,scores in points.items()} for seed,points in panels.items()}
    save(args.output, dict(scheduled_steps=STEPS, cases_per_arm=len(heldout), completed_seeds=finished,
                           counts_by_seed=counts, differences=steps, heldout_convergence=heldout_convergence(panels, finished)))
    print(f'{len(finished)}/{len(panels)} full fixed-budget seeds',
          {seed: len(points) for seed, points in panels.items()}, flush=True)


if __name__ == '__main__':
    main()
