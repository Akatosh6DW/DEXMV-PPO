"""Replay ranked recovery students from an identical verified teacher prefix."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import subprocess
from time import sleep

import numpy as np

import probe_s09_recovery_student as probe
from report_s19_pose import verify_episodes
from run_s19_guidance_history import digest, read, save
from run_s19_s09_feedback_teacher import HISTORY, I27, OUTPUT, PHASE, ROOT, run_stage
from run_s19_s09_teacher_neighborhood import replay as replay_neighborhood


TAKEOVER = 'ranked_student_takeover'
RANK = 'D44_teacher_full_pool'
LONG_DATA = 'B12_feedback_ranked_recovery'
SHORT_DATA = 'B13_feedback_ranked_control'
WINDOW = 'B14_feedback_recovery_window'
EXPERTS = 'B15_feedback_recovery_experts'
ADAPTER = 'B16_feedback_connections_only'
PORTFOLIO_TAKEOVER = 'D49_portfolio_recovery_teacher'
STUDIES = {'D46_ranked_student': (None, SHORT_DATA, LONG_DATA), 'D47_window_student': (WINDOW,),
           'D48_expert_student': (EXPERTS,), 'D52_adapter_student': (ADAPTER,)}
MODES = {'closed': False, 'forced': True}
ENTRY = ROOT/'scripts/probe_s09_recovery_student.py'
EXPERT_ENTRY = ROOT/'scripts/probe_s09_expert_recovery_student.py'
CHECKPOINT = Path('step_000000000/params.pkl')


def verify(folder, teacher, runs, teacher_forced, cases, relative_checkpoint=CHECKPOINT):
    summary = read(folder/'summary.json')
    rows = read(folder/'results.json')
    expected = list(product(runs, cases))
    source = folder/ENTRY.name
    if ((summary['status'], summary['ranked_teacher_input'], summary['prefix_control_steps'],
         summary['teacher_forced_observations'], summary['cases'], summary['policies'])
            != ('completed', True, 40, teacher_forced, len(cases), len(runs))
            or Path(summary.get('checkpoint_relative_path', CHECKPOINT)) != relative_checkpoint
            or summary['teacher_collection_sha256'] != digest(teacher/'results.json')
            or summary['source_sha256'] != digest(source)
            or [(row['run'], row['seed']) for row in rows] != expected):
        raise ValueError(f'Incomplete ranked teacher takeover at {folder}')
    for row in rows:
        key = row['run'], row['seed']
        file = folder/f'{key[0]}_seed{key[1]}.npz'
        case = cases[key[1]]
        if ((row['teacher_forced_observations'], row['prefix_control_steps']) != (teacher_forced, 40)
                or row['checkpoint_sha256'] != digest(runs[key[0]]/relative_checkpoint)
                or row['teacher_trace_sha256'] != case['trace_sha256'] or row['trace_sha256'] != digest(file)
                or not 0 <= row['native_replay_max_qpos_error'] < 3e-6
                or not 0 <= row['native_replay_max_qvel_error'] < 1e-4):
            raise ValueError(f'Takeover cannot be traced to its native replay or checkpoint at {file}')
        verify_episodes([row], [key[1]])
        with (np.load(file, allow_pickle=False) as trace,
              np.load(teacher/case['trace_file'], allow_pickle=False) as target):
            np.testing.assert_array_equal(trace['seeds'], [key[1]])
            np.testing.assert_array_equal(trace['action'][0, :40], target['action'][0, :40])
            np.testing.assert_allclose(trace['qpos'][0, :40], target['qpos'][0, :40], atol=3e-6, rtol=0)
    return rows


def paired_results(closed, forced):
    for key in ('teacher_state_action_rmse_rad', 'teacher_prefix_action_rmse_rad'):
        np.testing.assert_allclose([row[key] for row in closed], [row[key] for row in forced], atol=1e-7, rtol=0)
    return [dict(policy=a['run'], seed=a['seed'], action_rmse_rad=a['teacher_state_action_rmse_rad'],
                 closed_hold_sec=a['hold_sec'], forced_hold_sec=b['hold_sec'],
                 closed_success=a['success30'], forced_success=b['success30'])
            for a, b in zip(closed, forced, strict=True)]


def cases_for(teacher):
    cases, _ = probe.load_cases(teacher, ranked=True)
    result = {row['seed']: row for row in cases}
    if len(result) != len(cases) or len(cases) > 2:
        raise ValueError(f'Duplicate or extra ranked teacher cases at {teacher}')
    return result


def historical():
    teacher = HISTORY/RANK
    cases = cases_for(teacher)
    report = {}
    for study, policies in STUDIES.items():
        paths = [HISTORY/job if job else I27.parent.parent for job in policies]
        runs = {path.name: path for path in paths}
        replays = {mode: verify(HISTORY/f'{study}_{mode}', teacher, runs, forced, cases)
                   for mode, forced in MODES.items()}
        report[study] = paired_results(replays['closed'], replays['forced'])
    candidate = HISTORY/'confirmation_portfolio_20261019/candidate'
    portfolio = verify(HISTORY/PORTFOLIO_TAKEOVER, teacher, {candidate.name: candidate}, False, cases, Path('params.pkl'))
    student_count = 2*sum(map(len, report.values()))
    return dict(seeds=list(cases), runs=report, portfolio_replays=portfolio,
                total_student_trajectories=student_count, portfolio_trajectories=len(portfolio),
                total_trajectories=student_count+len(portfolio))


def replay(arm, output):
    root = OUTPUT/arm
    teacher = root/RANK
    candidates = read(teacher/'summary.json')['canonical_successes']
    cases = cases_for(teacher) if candidates else {}
    report = {}
    if cases:
        for study, policies in STUDIES.items():
            paths = [root/job if job else PHASE/arm/'s13102/bc' for job in policies]
            runs = {path.name: path for path in paths}
            replays = {}
            entry = EXPERT_ENTRY if policies[0] in (EXPERTS, ADAPTER) else ENTRY
            for mode, forced in MODES.items():
                destination = output/f'{study}_{mode}'
                extra = ['--teacher-forced'] if forced else []
                run_stage(destination, entry, '--collector', teacher, '--ranked-teacher', '--prefix-steps', '40',
                          '--runs', *paths, *extra)
                replays[mode] = verify(destination, teacher, runs, forced, cases)
            report[study] = paired_results(replays['closed'], replays['forced'])
    else:
        output.mkdir(parents=True, exist_ok=True)
    save(output/'data_binding.json', dict(arm=arm, seeds=list(cases), replays=report,
         canonical_teacher_candidates=candidates, teacher_binding_sha256=digest(teacher/'data_binding.json')))


def replay_portfolio(arm, output):
    teacher = OUTPUT/arm/RANK
    binding = teacher/'data_binding.json'
    if not binding.is_file():
        print(f'Waiting for the matched portfolio takeover states at {teacher}', flush=True)
    while not binding.is_file():
        state = subprocess.run(['systemctl', '--user', 'is-active', '--quiet', 'dexmv-s19-s09-feedback-teacher.service'],
                               check=False)
        if state.returncode and not binding.is_file():
            raise RuntimeError(f'The matched D44 run has not provided a receipt at {teacher}')
        sleep(30)
    candidate = OUTPUT.parent/'specialist_history'/arm/'portfolio'
    weight = digest(candidate/'params.pkl')
    selection = read(candidate/'selection.json')
    if weight != selection['candidate_sha256']:
        raise ValueError(f'The D49 portfolio is detached from its selection at {candidate}')
    cases = cases_for(teacher) if read(teacher/'summary.json')['canonical_successes'] else {}
    rows = []
    if cases:
        target = output/'replay'
        run_stage(target, EXPERT_ENTRY, '--collector', teacher, '--ranked-teacher', '--prefix-steps', '40',
                  '--checkpoint-file', 'params.pkl', '--runs', candidate)
        rows = verify(target, teacher, {candidate.name: candidate}, False, cases, Path('params.pkl'))
    output.mkdir(parents=True, exist_ok=True)
    save(output/'data_binding.json', dict(arm=arm, matched_training_seeds=list(cases), rows=rows,
         successes=sum(row['success30'] for row in rows), additional_policy_updates=0,
         teacher_binding_sha256=digest(binding), source_parameters_sha256=weight,
         portfolio_selection_sha256=digest(candidate/'selection.json')))
    receipts = {name: output.parent.parent/name/output.name/'data_binding.json' for name in ('original', 'recovery')}
    if all(path.is_file() for path in receipts.values()):
        reports = {name: read(path) for name, path in receipts.items()}
        by_seed = {name: {row['seed']: row['success30'] for row in report['rows']} for name, report in reports.items()}
        shared = sorted(by_seed['original'].keys() & by_seed['recovery'].keys())
        save(output.parent.parent/'portfolio_takeover_comparison.json', dict(arms=reports, shared_training_seeds=shared,
             shared_successes={name: sum(scores[seed] for seed in shared) for name, scores in by_seed.items()}))
    replay_neighborhood(output/'neighborhood', teacher, candidate, list(cases))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--arm', choices=('original', 'recovery'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--portfolio', action='store_true')
    args = parser.parse_args()
    if args.audit:
        result = historical()
        save(OUTPUT/'archived_ranked_takeover_check.json', result)
        print(result['seeds'], result['total_student_trajectories'], result['portfolio_trajectories'], flush=True)
    elif args.arm and args.output:
        callback = replay_portfolio if args.portfolio else replay
        callback(args.arm, args.output)
    else:
        parser.error('Supply a matched policy arm and an output directory')


if __name__ == '__main__':
    main()
