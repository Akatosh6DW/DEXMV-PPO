"""Compare S03 online learning gains on common resets after accounting for the starting policies."""

from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import json
import numpy as np

from report_orca_suite import bootstrap_interval
from report_s19_s03_progress import check_seed
from run_s19_early_cube import CUBE, S03, digest, frozen, read


ARMS = ('recovery_R1', 'original', 'guided')
POLICY_FIELDS = {'group', 'method', 'seed', 'budget', 'output', 'checkpoint', 'stage', 'std',
                 'shaping', 'learning_rate'}


def cases_without_policy(job):
    return {key: value for key, value in job.items() if key not in POLICY_FIELDS}


def reference_inputs(seed, arm):
    config = read(CUBE/f's{seed}'/arm/'run_config.json')
    inputs = {field: digest(Path(config[field])) for field in ('model', 'reference')}
    if any(fingerprint != config[f'{field}_sha256'] for field, fingerprint in inputs.items()):
        raise ValueError(f'Source input changed for {seed}/{arm}')
    return inputs


def ordered(rows, cases):
    if len(rows) != len(cases) or set(rows) != set(cases):
        raise ValueError('Compared policies have different evaluation cases')
    return np.asarray([rows[case] for case in cases], dtype=np.int8)


def estimate(r1, other, r1_start, other_start):
    gain_r1, gain_other = r1-r1_start, other-other_start
    delta = gain_r1-gain_other
    raw_delta = r1-other
    return dict(difference=float(raw_delta.mean()), difference_ci95=bootstrap_interval(raw_delta),
                starting_difference=float((r1_start-other_start).mean()),
                recovery_gain=float(gain_r1.mean()), comparator_gain=float(gain_other.mean()),
                gain_difference=float(delta.mean()), gain_difference_ci95=bootstrap_interval(delta),
                recovery_wins_on_gain=int((delta.mean(axis=1) > 0).sum()))


def main():
    _, jobs, spec = frozen()
    protocol_hash = digest(S03/'evaluation_protocol.json')
    seeds = spec['training_seeds']
    starts = {condition: seed for group, seed, condition, budget in jobs if (group, budget) == ('zero', 0)}
    if len(set(starts.values())) != 1:
        raise ValueError('Expected one registered seed for the shared reference-only controls')
    anchor = next(iter(starts.values()))
    seed_results = {}
    for seed in seeds:
        _, policies, resets = check_seed(CUBE/f's{seed}', seed, jobs, protocol_hash)
        seed_results[seed] = policies, resets
    reference = {arm: reference_inputs(anchor, arm) for arm in ARMS[:2]}
    for seed in seeds:
        if any(reference_inputs(seed, arm) != inputs for arm, inputs in reference.items()):
            raise ValueError(f'Cannot share a reference-only result with {seed}')
    zero_policies, zero_resets = seed_results[anchor]

    results = defaultdict(dict)
    for condition, seed0 in starts.items():
        zero_job = jobs['zero', seed0, condition, 0]
        start = zero_policies[f'{condition}/0']
        cases = list(range(zero_job['eval_start'], zero_job['eval_start']+zero_job['eval_count']))
        r1_zero = ordered(start['recovery_R1_zero']['evaluation'], cases)
        original_zero = ordered(start['original_zero']['evaluation'], cases)
        for budget in sorted({budget for group, _, other, budget in jobs
                              if (group, other) == ('residual_tuned', condition)}):
            panel = f'{condition}/{budget}'
            for comparator, group in (('original', 'residual_tuned'), ('guided', 'guided_tuned')):
                inputs = []
                paired_seeds = []
                for seed, (policies, resets) in seed_results.items():
                    arms = policies[panel]
                    bc = policies.get(f'{condition}/0', {}).get('bc')
                    if not {'recovery_R1', comparator} <= arms.keys() or (comparator == 'guided' and bc is None):
                        continue
                    if cases_without_policy(jobs[group, seed, condition, budget]) != cases_without_policy(zero_job):
                        raise ValueError(f'Physics settings differ for {seed}/{panel}/{comparator}')
                    if any(resets[condition][case] != zero_resets[condition][case] for case in cases):
                        raise ValueError(f'Resets differ from the reference control for {seed}/{panel}')
                    other_zero = original_zero if comparator == 'original' else ordered(bc['evaluation'], cases)
                    inputs.append((ordered(arms['recovery_R1']['evaluation'], cases),
                                   ordered(arms[comparator]['evaluation'], cases), r1_zero, other_zero))
                    paired_seeds.append(seed)
                if inputs:
                    values = estimate(*(np.stack(column) for column in zip(*inputs)))
                    results[panel][comparator] = dict(training_seeds=paired_seeds,
                                                      cases_per_training_seed=len(cases), **values)

    record = dict(evaluation_protocol_sha256=protocol_hash, shared_reference_only_seed=anchor,
                  reference_inputs=reference, method='crossed paired bootstrap over training seeds and reset cases',
                  comparisons=results)
    path = CUBE/'S03_reference_adjusted_learning.json'
    with NamedTemporaryFile(mode='w', dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
        stream.write(json.dumps(record, indent=2)+'\n')
    Path(stream.name).replace(path)
    print(f'S03: {sum(map(len, results.values()))} reference-adjusted comparisons across {len(results)} panels')


if __name__ == '__main__':
    main()
