"""Replay the original S09 feedback-teacher searches on the matched BC policies."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys
from time import time_ns

from run_s19_guidance_history import digest, read, save
from run_s19_s09_phase_bc import OUTPUT as PHASE, DEMOS, SUITE


ROOT = SUITE.parents[1]
HISTORY = SUITE/'S09/bc_repair/ppo_improvement_20261018'
OUTPUT = SUITE/'S19/S09/feedback_teacher'
DEMONSTRATIONS = SUITE/'S09/demonstrations'
I27 = SUITE/'S09/bc_repair/I27_phase_s13102/step_000000000/params.pkl'
SEARCH = 'D18_bc_failed_state_teacher'
TIMING = 'D35_recovery_timing'
TEACHER = ROOT/'scripts/probe_s09_recovery_teacher.py'
TIMING_RUNNER = ROOT/'scripts/probe_s09_recovery_timing.py'


def audited_plan():
    collection = read(DEMONSTRATIONS/'dataset_manifest.json')
    split = collection.get('train_episodes', len(collection['seeds'])*3//4)
    eligible = collection['seeds'][:split]
    search = HISTORY/SEARCH
    timing = HISTORY/TIMING
    original = read(search/'protocol.json')
    measured = read(timing/'protocol.json')
    if (len(eligible) != 42 or original['seeds'] != eligible
            or set(eligible) & set(collection['seeds'][split:])
            or original['dataset_sha256'] != digest(DEMONSTRATIONS/'trajectories.npz')
            or original['model_sha256'] != digest(SUITE/'S09/inputs/model.xml')
            or original['bc_checkpoint_sha256'] != digest(I27)
            or not original['failed_only'] or original['smoke'] or original['prefix_seconds'] != 3.
            or (original['iterations'], original['popsize'], original['search_seed'], original['offset_bound_rad'])
               != (3, 4, 19201, .08)
            or measured['source_protocol_sha256'] != digest(search/'protocol.json')
            or measured['source_results_sha256'] != digest(search/'results.json')
            or measured['source_sha256'] != digest(TIMING_RUNNER)
            or measured['prefix_steps'] != [40, 60] or measured['search_horizon_steps'] != 160):
        raise ValueError('The historical feedback teacher no longer has the registered recipe')
    rows = read(search/'results.json')
    if [row['seed'] for row in rows] != eligible or not all(row['replay_identical'] for row in rows):
        raise ValueError('The historical feedback teacher is missing training cases')
    queried = [row['seed'] for row in rows if row['search_requested']]
    if queried != measured['seeds']:
        raise ValueError('The teacher timing stage changed the selected training cases')
    timings = {}
    for prefix in measured['prefix_steps']:
        records = read(timing/f'prefix_{prefix:03d}'/'teacher/results.json')
        if [row['seed'] for row in records] != queried:
            raise ValueError('The historical prefix comparison has different cases')
        timings[prefix] = dict(cases=len(records), successes=sum(row['selected_offset']['success30'] for row in records))
    d36 = HISTORY/'D36_early_recovery_dataset'
    early = read(d36/'dataset_manifest.json')
    b07 = read(HISTORY/'B07_feedback_early_recovery/run_config.json')
    d38_root = HISTORY/'D38_student_correction_round'
    d38 = read(d38_root/'protocol.json')
    corrected = read(d38_root/'dataset_manifest.json')
    d44_root = HISTORY/'D44_teacher_full_pool'
    d44 = read(d44_root/'protocol.json')
    d45 = HISTORY/'D45_ranked_recovery_dataset'
    ranked = read(d45/'dataset_manifest.json')
    early_teacher = timing/'prefix_040/teacher'
    if (early['teacher_protocol_sha256'] != digest(early_teacher/'protocol.json')
            or early['teacher_results_sha256'] != digest(early_teacher/'results.json')
            or early['dataset_sha256'] != digest(d36/'trajectories.npz')
            or b07['dataset_sha256'] != early['dataset_sha256']
            or d38['dataset_sha256'] != early['dataset_sha256']
            or d38['student_sha256'] != digest(HISTORY/'B07_feedback_early_recovery/step_000000000/params.pkl')
            or corrected['parent_dataset_sha256'] != early['dataset_sha256']
            or corrected['dataset_sha256'] != digest(d38_root/'trajectories.npz')
            or d44['origin_sha256'] != digest(d38_root/'protocol.json')
            or not set(d44['training_seeds']).issubset(read(d38_root/'queries.json'))
            or ranked['parent_dataset_sha256'] != corrected['dataset_sha256']
            or ranked['ranked_teacher_protocol_sha256'] != digest(d44_root/'protocol.json')
            or ranked['ranked_teacher_results_sha256'] != digest(d44_root/'results.json')
            or ranked['ranked_teacher_summary_sha256'] != digest(d44_root/'summary.json')
            or ranked['dataset_sha256'] != digest(d45/'trajectories.npz')):
        raise ValueError('The ranked feedback dataset is detached from its historical teacher')
    b15 = HISTORY/'B15_feedback_recovery_experts'
    expert = digest(b15/'step_000000000/params.pkl')
    e102 = HISTORY/'E102_feedback_expert_ppo'
    e103 = HISTORY/'E103_feedback_bc_residual'
    if (read(b15/'run_config.json')['dataset_sha256'] != ranked['dataset_sha256']
            or read(e102/'run_config.json')['checkpoint_sha256'] != expert
            or read(e103/'learned_base_config.json')['base_sha256'] != expert
            or any(manifest['seeds'][manifest['train_episodes']:] != collection['seeds'][split:]
                   or not set(manifest['seeds'][:manifest['train_episodes']]).issubset(eligible)
                   for manifest in (early, corrected, ranked))):
        raise ValueError('Feedback BC ancestry or historical development partition changed')
    return dict(eligible_seeds=eligible, historical_queried_seeds=queried, historical_timing=timings,
                historical_search_source_sha256=original['source_sha256'], replay_search_source_sha256=digest(TEACHER),
                exact_timing_source_sha256=digest(TIMING_RUNNER), historical_initial_teacher_sha256=digest(I27),
                original_base_trials=len(eligible), original_validation_seeds=collection['seeds'][split:],
                early_training_episodes=early['train_episodes'], corrected_training_episodes=corrected['train_episodes'],
                ranked_training_episodes=ranked['train_episodes'], historical_expert_checkpoint_sha256=expert)


def run_stage(out, entry, *arguments, receipt='summary.json'):
    if (out/receipt).is_file():
        return
    if out.exists():
        out.rename(out.with_name(f'{out.name}.interrupted.{time_ns()}'))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix('.log').open('a') as log:
        subprocess.run([sys.executable, '-u', entry, *map(str, arguments), '--output', out],
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def run(arm, plan):
    source = PHASE/arm/'s13102/bc'
    checkpoint = source/'step_000000000/params.pkl'
    binding = read(source/'s19_protocol.json')
    coverage = read(DEMOS/'coverage.json')
    if (binding['arm'] != arm or binding['seed'] != 13102 or binding['stage'] != 'bc'
            or binding['teacher_sha256'] != coverage['matched_dataset_sha256'][arm]):
        raise ValueError(f'The feedback teacher does not use the matched phase BC at {source}')
    start = digest(checkpoint)
    folder = OUTPUT/arm
    search = folder/SEARCH
    timing = folder/TIMING
    run_stage(search, TEACHER, '--bc-checkpoint', checkpoint, '--prefix-sec', '3', '--failed-only',
              '--training-count', len(plan['eligible_seeds']))
    config = read(search/'protocol.json')
    rows = read(search/'results.json')
    if (config['bc_checkpoint_sha256'] != start or config['seeds'] != plan['eligible_seeds']
            or [row['seed'] for row in rows] != plan['eligible_seeds']
            or config['source_sha256'] != plan['replay_search_source_sha256']
            or read(search/'summary.json')['status'] != 'completed'):
        raise ValueError(f'The teacher search differs from its registered input at {search}')
    queried = [row['seed'] for row in rows if row['search_requested']]
    if not queried:
        save(folder/'summary.json', dict(arm=arm, training_cases=len(rows), queried_seeds=[], timing_cases=0))
        return
    run_stage(timing, TIMING_RUNNER, '--probe', search)
    config = read(timing/'protocol.json')
    if (config['seeds'] != queried or config['checkpoint_sha256'] != start
            or config['source_protocol_sha256'] != digest(search/'protocol.json')
            or config['source_results_sha256'] != digest(search/'results.json')
            or read(timing/'summary.json')['status'] != 'completed'):
        raise ValueError(f'The teacher timing comparison differs from its search at {timing}')
    timings = {}
    for prefix in (40, 60):
        selected = read(timing/f'prefix_{prefix:03d}/teacher/results.json')
        timings[prefix] = dict(cases=len(selected), successes=sum(x['selected_offset']['success30'] for x in selected))
    save(folder/'summary.json', dict(arm=arm, checkpoint_sha256=start, training_cases=len(rows), queried_seeds=queried,
                                    timing=timings, search_protocol_sha256=digest(search/'protocol.json'),
                                    timing_protocol_sha256=digest(timing/'protocol.json')))
    print(arm, queried, timings, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('original', 'recovery'))
    args = parser.parse_args()
    plan = audited_plan()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save(OUTPUT/'archive_plan.json', plan)
    if args.arm:
        run(args.arm, plan)
        subprocess.run([sys.executable, '-u', ROOT/'scripts/run_s19_s09_feedback_data.py', '--arm', args.arm],
                       cwd=ROOT, check=True)
    else:
        print('Historical teacher cases', plan['historical_queried_seeds'], plan['historical_timing'], flush=True)


if __name__ == '__main__':
    main()
