"""Resume the registered CPU matrix from the historical audit saved in the S19 release."""
import argparse
import csv
import copy
import json
from pathlib import Path

import numpy as np

from evaluate_s19_pose import ROOT, archived_reset_file, digest
from run_s09_study import check_protocol
from run_s19_pose_matrix import STEPS, audit, evaluate_seed, freeze, load, report_progress, summarize, train


FORMAL = ROOT / 'S19/S09/formal'
ARCHIVE_SHA256 = 'cd4eb8f623f83715c9ead4d854c63375908acf73a1cdf32390cf6fc2ed51025b'


def audit_handoff(protocol):
    path = FORMAL / 'archive.json'
    if digest(path) != ARCHIVE_SHA256:
        raise ValueError('Historical audit differs from the December 4 S19 release')
    archive = load(path)
    for name, row in archive['train'].items():
        run = ROOT / 'S09/train' / name
        with (run / 'metrics.csv').open() as stream:
            metrics = list(csv.DictReader(stream))
        if [int(point['step']) for point in metrics] != list(STEPS):
            raise ValueError(f'Historical checkpoint grid differs for {name}')
        for point in metrics:
            counts = row['development'][point['step']]
            if counts['success30']/counts['cases'] != float(point['success30']):
                raise ValueError(f'Historical success counts differ for {name}')
        final = run / f'step_{STEPS[-1]:09d}/params.pkl'
        if digest(final) != row['checkpoints'][str(STEPS[-1])]:
            raise ValueError(f'Published final policy differs for {name}')
    for stratum, (start, count) in protocol['test_strata'].items():
        anchor = archived_reset_file('S09', stratum)
        previous = FORMAL / 'heldout/ppo_s9102' / stratum / 'step_000000000.json'
        if digest(anchor) != load(previous)['protocol']['archived_initial_qpos_sha256']:
            raise ValueError(f'Historical reset archive differs for {stratum}')
        with np.load(anchor, allow_pickle=False) as states:
            np.testing.assert_array_equal(states['seeds'], range(start, start+count))
    print('S09 release audit, published final weights, historical counts and all reset archives verified.', flush=True)


def published_first_seed(strata, arms):
    original = FORMAL / 'paired_s9101.json'
    if digest(original) != 'ec3722ab8669a9e75abe3ba3dc0967f6bc43d340208e8015567890d3cca02136':
        raise ValueError('The original first-seed S09 results changed')
    ordered = [arms[name].name for name in ('recovery_R1','original','ppo','guided')]
    new = audit(FORMAL/'heldout','S09',ordered,list(strata),pool_directions=True)
    prior_schema = copy.deepcopy(json.loads(json.dumps(new)))
    added = ('first_threshold_step','sustained_onset_step','confirmation_step',
             'first_step_sustained_to_end','confirmation_step_sustained_to_end')
    curves = [model['curve'] for group in prior_schema['strata'].values() for model in group['curves'].values()]
    curves.extend(prior_schema['fixed_direction_summary']['curves'].values())
    for curve in curves:
        for field in added:
            curve.pop(field)
    if prior_schema != load(original):
        raise ValueError('First-seed replay or original convergence statistics differ from the release')
    freeze(FORMAL/'paired_s9101_handoff.json',new)
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--train-only', action='store_true')
    args = parser.parse_args()
    protocol = check_protocol()
    audit_handoff(protocol)
    if args.audit_only:
        return
    seeds = protocol['train_seeds']
    dev = protocol['development_seeds']
    strata = protocol['test_strata']
    runs = train('S09', FORMAL, protocol, [seeds[-1]], dev)
    if args.train_only:
        return
    runs.update(train('S09', FORMAL, protocol, seeds[:-1], dev))
    studies = {seeds[0]:published_first_seed(strata,runs[seeds[0]])}
    for seed in seeds[1:]:
        studies[seed] = evaluate_seed('S09', FORMAL, strata, seed, runs[seed])
    freeze(FORMAL / 'complete.json', summarize('S09', FORMAL, strata, runs, studies))
    report_progress('S09', FORMAL, strata, seeds, dev, FORMAL / 'verified_progress.json')


if __name__ == '__main__':
    main()
