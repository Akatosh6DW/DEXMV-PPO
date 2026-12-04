"""Separate 30-second holds from subsequent scoring failures in S03 double mass."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from report_orca_suite import bootstrap_interval
from report_s19_cube import episode_outcomes
from report_s19_s03_progress import ONLINE_BUDGETS
from report_s19_s03_transfer import read_arm
from run_s19_early_cube import ARMS, CUBE, S03, digest, frozen, s03_runs


CONDITION = 'B4_mass'
METRICS = ('held_30', 'strict', 'scoring_failure_after_hold')


def collect(seeds, jobs, protocol_hash, budgets=ONLINE_BUDGETS):
    reports = {step: {arm: [] for arm in ARMS} for step in budgets}
    trials = {step: {arm: [] for arm in ARMS} for step in budgets}
    anchor = None
    for seed in seeds:
        root = CUBE/f's{seed}'
        for arm, directory, step, conditions, extra in s03_runs(jobs, seed):
            if extra or step not in budgets or CONDITION not in conditions:
                continue
            job = jobs[ARMS[arm], seed, CONDITION, step]
            rows = {}
            scores, resets, weight = read_arm(root/directory, job, protocol_hash, run=root/arm, contact_rows=rows)
            if len(resets) != job['eval_count']:
                raise ValueError(f'Incomplete {CONDITION} replay: {seed}/{arm}/{step}')
            if anchor is None:
                anchor = resets
            elif anchor != resets:
                raise ValueError(f'Different {CONDITION} test initial states: {seed}/{arm}/{step}')
            episodes = sorted(rows['evaluation'], key=lambda row: row['seed'])
            outcomes = episode_outcomes(episodes)
            held = outcomes != 'hold_under_30s'
            strict = np.array([scores['evaluation'][case] for case in sorted(resets)])
            np.testing.assert_array_equal(strict, outcomes == 'success')
            missed = held & ~strict
            evidence = np.array([held, strict, missed], dtype=int)
            trials[step][arm].append(evidence)
            reports[step][arm].append(dict(seed=seed, cases=len(resets), weight_sha256=weight,
                                           acquired=sum(row['acquisition_sec'] is not None for row in episodes),
                                           scores=dict(zip(METRICS, evidence.sum(axis=1).tolist(), strict=True)),
                                           rejected_after_hold_by_reason=dict(Counter(outcomes[missed]))))
    if any(len(rows) != len(seeds) for arms in trials.values() for rows in arms.values()):
        raise ValueError('Every method must cover the same seeds and requested budgets')
    return reports, {step: {arm: np.stack(cases, axis=1) for arm, cases in arms.items()}
                     for step, arms in trials.items()}


def estimates(values):
    return {metric: dict(difference=float(matrix.mean()), net_cases=int(matrix.sum()),
                         crossed_bootstrap_95=bootstrap_interval(matrix))
            for metric, matrix in zip(METRICS, values, strict=True)}


def report(seeds, jobs, protocol_hash, budgets=ONLINE_BUDGETS):
    cohorts, results = collect(seeds, jobs, protocol_hash, budgets)
    early, late = ONLINE_BUDGETS
    paired_budgets = early in results and late in results
    by_method = {arm: estimates(results[late][arm]-results[early][arm]) for arm in ARMS} if paired_budgets else {}
    mapped = 'recovery_R1'
    contrasts = {}
    for arm in (name for name in ARMS if name != mapped):
        deltas = {step: results[step][mapped]-results[step][arm] for step in budgets}
        contrasts[arm] = dict(by_budget={step: estimates(delta) for step, delta in deltas.items()})
        if paired_budgets:
            contrasts[arm]['difference_in_budget_gain'] = estimates(deltas[late]-deltas[early])
    return dict(evaluation_protocol_sha256=protocol_hash, condition=CONDITION, training_seeds=seeds,
                exact_common_initial_qpos=True, by_budget=cohorts, within_method_budget_gain=by_method,
                r1_contrasts=contrasts)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, nargs='+', required=True)
    parser.add_argument('--budget', type=int, choices=ONLINE_BUDGETS, help='Audit one frozen checkpoint')
    args = parser.parse_args()
    _, jobs, study = frozen()
    if len(args.seed) != len(set(args.seed)) or not set(args.seed) <= set(study['training_seeds']):
        parser.error('Select distinct training seeds from the frozen S03 protocol')
    budgets = ONLINE_BUDGETS if args.budget is None else (args.budget,)
    result = report(args.seed, jobs, digest(S03/'evaluation_protocol.json'), budgets)
    with NamedTemporaryFile(mode='w', dir=args.output.parent, prefix=f'.{args.output.name}.', delete=False) as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    Path(stream.name).replace(args.output)


if __name__ == '__main__':
    main()
