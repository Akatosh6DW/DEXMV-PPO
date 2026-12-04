"""Repeat the registered E105 endpoint and native audit on its original batch."""

from argparse import ArgumentParser
import csv
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

import evaluate_s09_mode_expert_quality as legacy
import run_s09_ppo_improvement as improvement
from report_s19_pose import verify_episodes
from run_s19_guidance_history import digest, read, save
from run_s19_s09_feedback_teacher import run_stage
from run_s19_s09_specialist_history import FAILURE_REPLAY, HISTORY, OPTION_KEYS, OUTPUT, ROOT
from s19_ppo_resume import instrument


TRIAL = 'E105_experts_long_s14123'
TRAINING_STEP = 'step_000655360'
ZERO = 'step_000000000'
SEEDS = list(range(130024, 130032))
CASE = 130027


def verified(folder, parent):
    config = read(folder/'run_config.json')
    summary = read(folder/'summary.json')
    step = folder/ZERO
    checkpoint = parent/'params.pkl'
    if ((config['steps'], config['eval_start'], config['eval_count'], config['eval_batch']) != (0, SEEDS[0], 8, 8)
            or config['checkpoint_sha256'] != digest(checkpoint) or digest(step/'params.pkl') != digest(checkpoint)
            or summary['status'] != 'completed' or summary['final_step']):
        raise ValueError(f'D55 did not reuse its registered E105 endpoint at {folder}')
    before = {row['seed']: row for row in read(parent/'episodes.json')}
    episodes = read(step/'episodes.json')
    verify_episodes(episodes, SEEDS)
    for row in episodes:
        if any(row[key] != value for key, value in before[row['seed']].items()):
            raise ValueError(f'D55 did not reproduce the exact original eight-case batch at {folder}')
    with (np.load(parent/'initial_states.npz', allow_pickle=False) as first,
          np.load(step/'initial_states.npz', allow_pickle=False) as second):
        indices = [list(first['seeds']).index(seed) for seed in SEEDS]
        np.testing.assert_array_equal(second['seeds'], SEEDS)
        np.testing.assert_array_equal(first['qpos'][indices], second['qpos'])
    audit = step/'native_replay_audit.json'
    proof = read(audit)
    trace_path = step/'preview_trajectories.npz'
    if (proof['status'] != 'verified' or not proof['exact_original_evaluation_reproduced']
            or proof['checkpoint_sha256'] != digest(checkpoint) or proof['trace_sha256'] != digest(trace_path)
            or CASE not in [row['seed'] for row in proof['episodes']]):
        raise ValueError(f'The original high-load case lacks native verification at {folder}')
    case = next(row for row in episodes if row['seed'] == CASE)
    with np.load(trace_path, allow_pickle=False) as trace:
        index = list(trace['seeds']).index(CASE)
        mask = trace['active'][index].astype(bool)
        values = trace['audit'][index, mask]
        elapsed = (np.flatnonzero(mask)+1)*.05
        holds = trace['hold'][index, mask]
    released = values[:, 10] > 0
    maximum_force = float(values[:, 7].max())
    max_depth = float(values[released, 6].max(initial=0))
    if maximum_force != case['peak_force_n'] or max_depth != case['max_released_penetration_m']:
        raise ValueError(f'D55 contact extrema do not match the episode scores at {folder}')
    timeline = [dict(time_s=float(end), thumb_load_n=float(frame[0]), opposing_load_n=float(max(frame[1:5])),
                     peak_force_n=float(frame[7]), depth_mm=float(1000*frame[6]), clean_hold_sec=float(hold),
                     released=bool(frame[10]), valid=bool(frame[11])) for end, frame, hold in zip(elapsed, values, holds, strict=True)]
    evidence = dict(seeds=SEEDS, source_checkpoint_sha256=digest(checkpoint), native_audit_sha256=digest(audit),
                    trajectories_sha256=digest(trace_path), exact_e105_fields=True, policy_updates=0, case=case,
                    peak_force_interval_end_s=float(elapsed[values[:, 7].argmax()]),
                    released_max_depth_interval_ends_s=elapsed[released & (values[:, 6] == max_depth)].tolist())
    return evidence, timeline


def collect(arm, output):
    folder = HISTORY/FAILURE_REPLAY
    config = read(folder/'run_config.json')
    wrappers = (legacy, legacy.quality, legacy.quality.quality)
    if any(config['sources'][Path(module.__file__).name] != digest(Path(module.__file__)) for module in wrappers):
        raise ValueError('The historical D55 failure evaluator changed')
    redirected, _ = instrument(improvement.main, (
        ('root = runner.ROOT/"artifacts/orca_benchmark_suite/S09/bc_repair/ppo_improvement_20261018"', 'root = output_root'),
    ), output_root=OUTPUT)
    checkpoint = OUTPUT/arm/TRIAL/TRAINING_STEP/'params.pkl'
    options = ['--input', config['input'], '--method', 'guided', '--checkpoint', str(checkpoint),
               '--allow-cpu', '--output', str(output)]
    for key in OPTION_KEYS:
        options.extend(('--'+key.replace('_', '-'), str(config[key])))
    with patch.object(improvement, 'main', redirected), patch.object(sys, 'argv', [sys.argv[0], *options]):
        legacy.main()
    subprocess.run([sys.executable, ROOT/'scripts/audit_s09_matched_experts.py', '--run', output,
                    '--reproduce-evaluation'], cwd=ROOT, check=True)
    evidence, rows = verified(output, checkpoint.parent)
    with (output/'contact_timeline.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(output/'data_binding.json', dict(arm=arm, evidence=evidence,
         contact_timeline_sha256=digest(output/'contact_timeline.csv')))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--arm', choices=('original', 'recovery'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.audit:
        evidence, _ = verified(HISTORY/FAILURE_REPLAY, HISTORY/TRIAL/TRAINING_STEP)
        save(OUTPUT/'archived_d55_check.json', evidence)
        print(evidence['case']['seed'], evidence['peak_force_interval_end_s'], flush=True)
    elif args.arm and args.output:
        collect(args.arm, args.output)
    elif args.arm:
        run_stage(OUTPUT/args.arm/FAILURE_REPLAY, Path(__file__).resolve(), '--arm', args.arm, receipt='data_binding.json')
    else:
        parser.error('Supply a reconstructed E105 arm or audit the archive')


if __name__ == '__main__':
    main()
