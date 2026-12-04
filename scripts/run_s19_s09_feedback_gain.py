"""Replay the historical zero and quarter feedback gains from each B15 run."""

from argparse import ArgumentParser
from pathlib import Path
import pickle
import sys
from unittest.mock import patch

import numpy as np

from analyze_s09_recovery_experts import equal_tree
from make_s09_feedback_gain import scaled_experts
from report_s19_cube import paired
from report_s19_pose import verify_episodes
from run_s09_bc_conditioned import ModeConditionedGrasp
from run_s09_mode_experts import ARCHITECTURE, expert_networks
from run_s19_guidance_history import digest, read, save
from run_s19_s09_feedback_teacher import HISTORY, OUTPUT, ROOT, run_stage
from run_s19_s09_specialist_history import OPTION_KEYS
from run_s19_s09_teacher_takeover import EXPERTS
import run_s09_job as runner


GAIN = 'feedback_gain_replay'
JOBS = {'D50_feedback_zero': (0., 'B15_zero'), 'D51_feedback_quarter': (.25, 'B15_quarter')}
MAKE = ROOT/'scripts/make_s09_feedback_gain.py'
CHECKPOINT = Path('step_000000000/params.pkl')


def verified_gain(source, derived, gain):
    record = read(derived/'feedback_gain.json')
    checkpoint = derived/'params.pkl'
    expected, changed = scaled_experts(pickle.loads(source.read_bytes()), gain)
    if (record['status'] != 'derived_not_trained' or record['gain'] != gain or record['policy_updates']
            or record['changed_parameters'] != changed or not record['other_parameters_unchanged']
            or record['source_checkpoint_sha256'] != digest(source)
            or record['derived_checkpoint_sha256'] != digest(checkpoint) or record['source_sha256'] != digest(MAKE)):
        raise ValueError(f'Unexpected parameter intervention at {derived}')
    equal_tree(expected, pickle.loads(checkpoint.read_bytes()))
    return checkpoint, record


def compare(baseline, variants):
    config = read(baseline/'run_config.json')
    seeds = list(range(config['eval_start'], config['eval_start']+config['eval_count']))
    if seeds != list(range(130000, 130064)) or config['policy_architecture'] != ARCHITECTURE:
        raise ValueError(f'Unregistered B15 development cohort at {baseline}')
    control = read(baseline/'step_000000000/episodes.json')
    verify_episodes(control, seeds)
    original = {row['seed']: int(row['success30']) for row in control}
    result = {}
    for run, gain, derived in variants:
        checkpoint, record = verified_gain(baseline/CHECKPOINT, derived, gain)
        actual = read(run/'run_config.json')
        summary = read(run/'summary.json')
        if (actual['checkpoint_sha256'] != digest(checkpoint) or summary['status'] != 'completed' or summary['final_step']
                or any(actual[key] != config[key] for key in ('backend', 'model_sha256', 'reference_sha256', 'env_config',
                                                             'orientation', 'policy_architecture', 'eval_start', 'eval_count', 'eval_batch'))):
            raise ValueError(f'The gain evaluation changed the B15 physics or development panel at {run}')
        equal_tree(pickle.loads(checkpoint.read_bytes()), pickle.loads((run/CHECKPOINT).read_bytes()))
        with (np.load(baseline/'step_000000000/initial_states.npz', allow_pickle=False) as left,
              np.load(run/'step_000000000/initial_states.npz', allow_pickle=False) as right):
            np.testing.assert_array_equal(left['seeds'], seeds)
            np.testing.assert_array_equal(right['seeds'], seeds)
            np.testing.assert_array_equal(left['qpos'], right['qpos'])
        episodes = read(run/'step_000000000/episodes.json')
        verify_episodes(episodes, seeds)
        results = {row['seed']: int(row['success30']) for row in episodes}
        if summary['success30']['last'] != sum(results.values())/len(seeds):
            raise ValueError(f'Success counts differ from the registered evaluator at {run}')
        result[run.name] = dict(gain=gain, successes=sum(results.values()), scores=results, minus_baseline=paired(results, original),
                                changed_parameters=record['changed_parameters'], evaluated_weight_sha256=digest(run/CHECKPOINT))
    return dict(seeds=seeds, baseline_successes=sum(original.values()), baseline_scores=original, variants=result,
                policy_updates=0)


def run_eval(arm, job, output):
    cfg = read(HISTORY/job/'run_config.json')
    baseline = OUTPUT/arm/EXPERTS
    gain, _ = JOBS[job]
    checkpoint, _ = verified_gain(baseline/CHECKPOINT, output.parent/'derived'/job, gain)
    options = ['--input', cfg['input'], '--method', 'guided', '--checkpoint', str(checkpoint),
               '--allow-cpu', '--output', str(output)]
    for key in OPTION_KEYS:
        options.extend(('--'+key.replace('_', '-'), str(cfg[key])))
    with (expert_networks(), patch.object(runner, 'OrcaS09Grasp', ModeConditionedGrasp),
          patch.object(sys, 'argv', [sys.argv[0], *options])):
        runner.main()
    actual = read(output/'run_config.json')
    if actual['backend'] != 'cpu' or any(actual[key] != cfg[key] for key in OPTION_KEYS):
        raise ValueError(f'The gain evaluation did not preserve the registered recipe at {output}')
    save(output/'run_config.json', dict(actual, policy_architecture=ARCHITECTURE))
    save(output/'gain_evaluation.json', dict(arm=arm, gain=gain, input_sha256=digest(checkpoint),
         summary_sha256=digest(output/'summary.json')))


def replay(arm, output):
    baseline = OUTPUT/arm/EXPERTS
    variant_paths = []
    for job, (gain, _) in JOBS.items():
        derived = output/'derived'/job
        run_stage(derived, MAKE, '--source', baseline/CHECKPOINT, '--gain', gain, receipt='feedback_gain.json')
        target = output/job
        run_stage(target, Path(__file__).resolve(), '--arm', arm, '--job', job, receipt='gain_evaluation.json')
        variant_paths.append((target, gain, derived))
    report = compare(baseline, variant_paths)
    save(output/'data_binding.json', dict(arm=arm, baseline_sha256=digest(baseline/CHECKPOINT), **report))
    sources = {name: OUTPUT/name/GAIN/'data_binding.json' for name in ('original', 'recovery')}
    if all(path.is_file() for path in sources.values()):
        reports = {name: read(path) for name, path in sources.items()}
        original, recovery = reports['original'], reports['recovery']
        if original['seeds'] != recovery['seeds']:
            raise ValueError('The gain interventions use different development initial states')
        with (np.load(OUTPUT/'original'/EXPERTS/'step_000000000/initial_states.npz', allow_pickle=False) as left,
              np.load(OUTPUT/'recovery'/EXPERTS/'step_000000000/initial_states.npz', allow_pickle=False) as right):
            np.testing.assert_array_equal(left['qpos'], right['qpos'])
        effects = {}
        for job in JOBS:
            changes = {name: {seed: score-row['baseline_scores'][seed] for seed, score in row['variants'][job]['scores'].items()}
                       for name, row in reports.items()}
            effects[job] = paired(changes['recovery'], changes['original'])
        save(OUTPUT/'feedback_gain_comparison.json', dict(seeds=original['seeds'], initial_qpos_identical=True,
             recovery_minus_original_gain_effect=effects, sources={name: digest(path) for name, path in sources.items()}))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--arm', choices=('original', 'recovery'))
    parser.add_argument('--job', choices=JOBS)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.audit:
        variants = [(HISTORY/job, gain, HISTORY/'feedback_gain_inputs'/name) for job, (gain, name) in JOBS.items()]
        result = compare(HISTORY/EXPERTS, variants)
        save(OUTPUT/'archived_feedback_gain_check.json', result)
        print(result['baseline_successes'], {name: row['successes'] for name, row in result['variants'].items()}, flush=True)
    elif args.arm and args.job and args.output:
        run_eval(args.arm, args.job, args.output)
    else:
        parser.error('Supply a matched B15 gain intervention or audit the archive')


if __name__ == '__main__':
    main()
