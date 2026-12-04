"""Repeat the frozen-policy S09 noise diagnostic on both matched BC starts."""

from argparse import ArgumentParser
import csv
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import analyze_s09_temporal_noise as analysis
import probe_s09_temporal_noise as probe
from run_s19_guidance_history import digest, read, save
from run_s19_s09_feedback_teacher import HISTORY, I27, PHASE, run_stage
from s19_ppo_resume import instrument


STUDY = 'D42_temporal_noise'
OUTPUT = PHASE.parent/'specialist_history'
ACTORS = ('original', 'recovery')
SEEDS = list(range(250000, 250032))
ARMS = [['deterministic', 1, 0., 1], ['independent', 1, .03, 2], ['hold4', 4, .03, 2]]


def phase_checkpoint(arm):
    source = PHASE/arm/'s13102/bc'
    binding = read(source/'s19_protocol.json')
    if (binding['arm'], binding['seed'], binding['stage']) != (arm, 13102, 'bc'):
        raise ValueError(f'D42 requires the matched phase BC checkpoint at {source}')
    return source/'step_000000000/params.pkl'


def collect(source, output, smoke=False):
    entry, _ = instrument(probe.main, (
        ('source=ROOT/"artifacts/orca_benchmark_suite/S09/bc_repair/I27_phase_s13102"', 'source=source_override'),
    ), source_override=source.parent.parent)
    argv = [sys.argv[0], '--output', str(output)]
    with patch.object(sys, 'argv', [*argv, *(['--smoke'] if smoke else [])]):
        entry()


def audit(folder, checkpoint, output):
    summary = read(folder/'summary.json')
    reference = read(HISTORY/STUDY/'summary.json')
    engine = ('probe_s09_temporal_noise.py', 'run_s09_job.py', 'orca_s09_env.py',
              'orca_native_physics.py', 's09_suspension.py')
    if (summary['seeds'] != SEEDS or summary['arms'] != ARMS or summary['backend'] != 'cpu'
            or summary['batch'] != 8 or summary['checkpoint_sha256'] != digest(checkpoint)
            or any(summary['sources'][name] != reference['sources'][name] for name in engine)):
        raise ValueError(f'D42 no longer matches its historical reset and exploration protocol at {folder}')
    entry, _ = instrument(analysis.main, (
        ('folder=root/"artifacts/orca_benchmark_suite/S09/bc_repair/ppo_improvement_20261018/D42_temporal_noise"',
         'folder=source_folder'),
        ('digest(root/"artifacts/orca_benchmark_suite/S09/bc_repair/I27_phase_s13102/step_000000000/params.pkl")',
         'digest(source_checkpoint)'),
        ('out=folder/"report"', 'out=report_folder'),
    ), source_folder=folder, source_checkpoint=checkpoint, report_folder=output)
    entry()
    evidence = read(output/'evidence.json')
    if evidence['status'] != 'verified' or evidence['summary_sha256'] != digest(folder/'summary.json'):
        raise ValueError(f'Incomplete D42 audit at {output}')
    return evidence


def initial_states(folder):
    states = []
    for seed in SEEDS:
        with np.load(folder/f'deterministic/draw_0/seed{seed}.npz', allow_pickle=False) as trace:
            states.append(trace['initial_qpos'])
    return np.stack(states)


def compare():
    folders = {arm: OUTPUT/arm/STUDY for arm in ACTORS}
    if not all((path/'verified.json').is_file() for path in folders.values()):
        return
    np.testing.assert_array_equal(*(initial_states(path) for path in folders.values()))
    samples = {}
    for arm, path in folders.items():
        with (path/'report/per_seed.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        if [int(row['seed']) for row in rows] != SEEDS:
            raise ValueError(f'Unmatched D42 initial-state samples at {path}')
        samples[arm] = {mode: np.asarray([float(row[mode]) for row in rows]) for mode, *_ in ARMS}

    resamples = np.random.default_rng(270042).integers(0, len(SEEDS), size=(10000, len(SEEDS)))
    outcomes = {}
    for mode, baseline in (('independent', 'deterministic'), ('hold4', 'deterministic'), ('hold4', 'independent')):
        effects = {arm: values[mode]-values[baseline] for arm, values in samples.items()}
        change = effects['recovery']-effects['original']
        outcomes[f'{mode}_minus_{baseline}'] = dict(within_arm={arm: float(values.mean()) for arm, values in effects.items()},
                                                   recovery_minus_original=float(change.mean()),
                                                   initial_state_bootstrap_95=np.quantile(change[resamples].mean(axis=1),
                                                                                          [.025, .975]).tolist())
    save(OUTPUT/'temporal_noise_comparison.json', dict(seeds=SEEDS, matched_qpos=True, effects=outcomes,
         scope='Frozen-policy diagnostic with repeated noise draws clustered by initial state'))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ACTORS)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    if args.audit:
        audit(HISTORY/STUDY, I27, OUTPUT/'archived_temporal_noise')
    elif args.arm and args.output:
        collect(phase_checkpoint(args.arm), args.output)
    elif args.arm:
        output = OUTPUT/args.arm/STUDY
        run_stage(output, Path(__file__).resolve(), '--arm', args.arm)
        evidence = audit(output, phase_checkpoint(args.arm), output/'report')
        initial = initial_states(output)
        archived = initial_states(HISTORY/STUDY)
        np.testing.assert_allclose(initial, archived, atol=2e-7, rtol=0)
        save(output/'verified.json', dict(arm=args.arm, evidence=evidence,
             initial_qpos_max_delta=float(np.max(np.abs(initial-archived)))))
        compare()
    else:
        parser.error('Supply a matched BC arm or audit the archive')


if __name__ == '__main__':
    main()
