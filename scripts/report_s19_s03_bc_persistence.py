"""Measure whether early BC+PPO gains persist on the same S03 test cases."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from report_orca_suite import bootstrap_interval
from report_s19_cube import episode_outcomes
from report_s19_s03_progress import ONLINE_BUDGETS
from report_s19_s03_transfer import CONDITIONS, read_arm
from run_s19_early_cube import ARMS, CUBE, S03, digest, frozen, s03_runs


CHECKPOINTS = (0, *ONLINE_BUDGETS)


def read_curve(seed, condition, jobs, protocol_hash):
    root = CUBE/f's{seed}'
    panels = {}
    for arm, directory, step, conditions, control in s03_runs(jobs, seed):
        if arm != 'guided' or condition not in conditions or step not in CHECKPOINTS:
            continue
        job = jobs[control[1] if control else ARMS[arm], seed, condition, step]
        rows = {}
        scores, resets, weight = read_arm(root/directory, job, protocol_hash, run=root/arm, contact_rows=rows)
        if len(resets) != job['eval_count']:
            return None
        ordered = sorted(rows['evaluation'], key=lambda row: row['seed'])
        outcomes = episode_outcomes(ordered)
        successes = np.array([scores['evaluation'][case] for case in sorted(resets)], dtype=int)
        np.testing.assert_array_equal(outcomes == 'success', successes)
        panels[step] = (resets, weight, outcomes, successes)
    if set(panels) != set(CHECKPOINTS):
        raise ValueError(f'Missing registered BC checkpoint for {seed}/{condition}')
    reset, _, _, _ = panels[0]
    if any(panels[step][0] != reset for step in CHECKPOINTS):
        raise ValueError(f'BC evaluation resets differ across checkpoints for {seed}/{condition}')
    first, short, long = (panels[step][3] for step in CHECKPOINTS)
    return (reset, {step: panels[step][1] for step in CHECKPOINTS},
            first*4 + short*2 + long, panels[CHECKPOINTS[-1]][2])


def report_condition(condition, seeds, jobs, protocol_hash):
    cohort = {seed: curve for seed in seeds if (curve := read_curve(seed, condition, jobs, protocol_hash)) is not None}
    if not cohort:
        return dict(training_seeds=[], incomplete_training_seeds=seeds)
    anchor = next(iter(cohort.values()))[0]
    if any(curve[0] != anchor for curve in cohort.values()):
        raise ValueError(f'BC evaluation resets differ across training seeds for {condition}')
    codes = np.stack([curve[2] for curve in cohort.values()])
    paths = {format(path, '03b'): int(np.count_nonzero(codes == path)) for path in range(8)}
    lost = {}
    for path in (2, 6):
        counts = Counter()
        for _, _, code, outcomes in cohort.values():
            counts.update(outcomes[code == path])
        lost[format(path, '03b')] = dict(counts)
    late_success = ((codes & 1) != 0).astype(int)
    short_success = ((codes & 2) != 0).astype(int)
    net_late_change = late_success-short_success
    return dict(training_seeds=list(cohort), incomplete_training_seeds=[seed for seed in seeds if seed not in cohort],
                exact_common_initial_qpos=True, cases_per_training_seed=len(anchor),
                weight_sha256_by_seed={seed: curve[1] for seed, curve in cohort.items()}, counts_by_success_path=paths,
                short_budget_gains=paths['010']+paths['011'], short_budget_gains_retained=paths['011'],
                late_failure_reasons_by_success_path=lost,
                late_minus_short=dict(difference=float(net_late_change.mean()),
                                      crossed_bootstrap_95=bootstrap_interval(net_late_change)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    _, jobs, study = frozen()
    protocol_hash = digest(S03/'evaluation_protocol.json')
    conditions = {name: report_condition(name, study['training_seeds'], jobs, protocol_hash)
                  for name in CONDITIONS[:-1]}
    result = dict(evaluation_protocol_sha256=protocol_hash, checkpoints=CHECKPOINTS,
                  success_path_definition='Digits in checkpoint order; 1 is strict success and 0 is failure.',
                  conditions=conditions)
    with NamedTemporaryFile(mode='w', dir=args.output.parent, prefix=f'.{args.output.name}.', delete=False) as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    Path(stream.name).replace(args.output)


if __name__ == '__main__':
    main()
