"""Repeat the four frozen S03 development recipes and the force calibration."""

from argparse import ArgumentParser, Namespace
import csv
from itertools import product
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from replay_s19_s03_tests import complete, replay_evaluator
from report_s19_cube import convergence
from report_s19_s02 import case_scores, initial_states
from run_orca_s03_confirmation import FORCES, select_force
from run_orca_s03_development import candidate, rank
from run_s19_early_cube import CUBE, REFERENCE, ROOT, S03, wait_for_memory
from run_s19_cube_matrix import execute
from run_s19_guidance_history import digest, read, save


PROTOCOL = S03/'development_protocol.json'
OUTPUT = CUBE/'S03_development'
METHODS = dict(ppo='pure', guided='guided', residual='original')


def curve(run, steps, cases, anchor):
    with (run/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if [int(row['step']) for row in rows] != steps:
        raise ValueError(f'Unexpected development checkpoint grid at {run}')
    scores = np.asarray([float(row['clean_success30']) for row in rows])
    for step, score in zip(steps, scores, strict=True):
        point = run/f'step_{step:09d}'
        if not (point/'params.pkl').is_file() or case_scores(point/'episodes.json', cases).mean() != score:
            raise ValueError(f'Missing development checkpoint or mismatched score at {point}')
        reset = initial_states(point/'initial_states.npz', cases)
        np.testing.assert_allclose(reset, anchor.setdefault('qpos', reset), atol=2e-7, rtol=0)
    result = convergence(np.asarray(steps), scores, .75)
    return dict(result, counts=(scores*len(cases)).astype(int).tolist(),
                auc_above_start=result['auc']-result['first'],
                final_force_n=float(rows[-1]['mean_finger_peak_n']))


def audit():
    protocol = read(PROTOCOL)
    selected = read(S03/'selected_recipes.json')
    if (set(protocol['methods']) != METHODS.keys() or protocol['rounds'] != 4
            or selected['source_protocol_sha256'] != digest(PROTOCOL)):
        raise ValueError('Unexpected frozen S03 development protocol')
    cases = protocol['eval_seeds']
    horizon = protocol['steps_per_trial']
    steps = [0, horizon//2, horizon]
    if cases != list(range(cases[0], cases[0]+len(cases))):
        raise ValueError('S03 development cases must remain contiguous')
    trials, old_curves, inputs, resets = [], {}, {}, {}
    chosen = {method: dict(protocol['base_recipes'][method]) for method in METHODS}
    best = {method: None for method in METHODS}
    for round_number, method in product(range(protocol['rounds']), METHODS):
        expected = candidate(method, round_number, chosen[method])
        decision = read(S03/f'development_rounds/r{round_number}.json')['decisions'][method]
        summaries = []
        for seed in protocol['seeds']:
            name = f'{method}__r{round_number}_s{seed}'
            path = S03/'jobs'/f'development__{name}.json'
            job = read(path)
            required = dict(stage='development', method=method, seed=seed, round=round_number,
                            steps=horizon, evals=len(steps), eval_start=cases[0], eval_count=len(cases), **expected)
            if any(job[key] != value for key, value in required.items()):
                raise ValueError(f'Archived development recipe changed at {path}')
            run = ROOT/job['output']
            config, summary = (read(run/file) for file in ('run_config.json','summary.json'))
            if any(d['job_sha256'] != digest(path) for d in (config, summary)):
                raise ValueError(f'Archived development provenance changed at {run}')
            for key in ('model', 'reference'):
                source = Path(config[key])
                sha = protocol['source_hashes'][str(source.relative_to(ROOT))]
                if (digest(source) != sha or config[f'{key}_sha256'] != sha
                        or inputs.setdefault(key, str(source)) != str(source)):
                    raise ValueError(f'Archived {key} differs at {run}')
            recipe = dict(required, task='cube', model=config['model'], reference=config['reference'],
                          interval=steps[1], method=METHODS[method] if method != 'residual' else 'residual')
            if method == 'guided':
                dataset, = (name for name in protocol['source_hashes'] if name.endswith('trajectories.npz'))
                sha = protocol['source_hashes'][dataset]
                if config['dataset_sha256'] != sha or digest(ROOT/dataset) != sha:
                    raise ValueError(f'Archived BC demonstration changed at {run}')
                recipe.update(dataset=str(ROOT/dataset), bc_updates=4000)
            observed = curve(run, steps, cases, resets)
            inputs.setdefault('historical_reset_example', str(run/'step_000000000/initial_states.npz'))
            if (observed['auc'], observed['last'], observed['best_step']) != (
                    summary['clean_auc'], summary['last'], summary['best_step']):
                raise ValueError(f'Archived control curve disagrees at {run}')
            old_curves[name] = observed
            summaries.append(summary)
            trials.append(dict(name=name, round=round_number, arm=METHODS[method], recipe=recipe))
            if method == 'residual':
                trials.append(dict(name=name.replace('residual__','recovery_R1__'), round=round_number,
                                   arm='recovery_R1', recipe=recipe))
        score = rank(summaries)
        accepted = best[method] is None or score > best[method]
        if (expected != decision['candidate'] or list(score) != decision['score']
                or accepted != decision['accepted']):
            raise ValueError(f'Archived recipe selection differs for {method} round {round_number}')
        if accepted:
            best[method], chosen[method] = score, expected
    if len(old_curves) != protocol['trial_count'] or chosen != selected['recipes']:
        raise ValueError('Incomplete S03 development archive or different final recipes')
    fit = read(REFERENCE.parent/'fit.json')
    if (fit['source_sha256'] != digest(Path(inputs['reference']))
            or fit['methods']['recovery']['ref_sha256'] != digest(REFERENCE)):
        raise ValueError('S03 reference differs from the fixed R1 mapping')
    return dict(protocol_sha256=digest(PROTOCOL), model_sha256=digest(Path(inputs['model'])),
                mapped_reference_sha256=digest(REFERENCE), steps=steps, cases=cases, inputs=inputs,
                historical_curves=old_curves, runs=trials)


def force_jobs():
    cases = read(S03/'confirmation_protocol.json')['force_development_seeds']
    original = {}
    jobs = []
    for force in FORCES:
        name = f'f{int(force*1000)}'
        path = S03/'jobs'/f'force_development__{name}.json'
        job = read(path)
        archived = ROOT/job['output']
        if job['push_force'] != force or not complete(archived, path, cases[0], len(cases), False):
            raise ValueError(f'Missing original S03 force calibration at {archived}')
        original[force] = read(archived/'evaluation/episodes.json')
        jobs.append([name, job])
    if select_force(original) != read(S03/'force_selection.json'):
        raise ValueError('Archived S03 force calibration differs from its original selection')
    return cases, jobs


def measured_force_ladder(results):
    pre = {force: [row for row in rows if row['valid_before_push']] for force, rows in results.items()}
    if all(pre.values()):
        return select_force(results)
    ladder = [dict(force_n=force, pre_valid=len(rows), total=len(results[force]),
                   post_valid_rate=float(np.mean([row['valid_one_second_after_push'] for row in rows])) if rows else None)
              for force, rows in pre.items()]
    return dict(selected_force_n=None, ladder=ladder, rule='requires pre-push grasps at every registered force',
                informative=any(row['post_valid_rate'] is not None and 0 < row['post_valid_rate'] < 1 for row in ladder))


def replay_forces(plan, cases, jobs, minimum_memory):
    root = OUTPUT/'force_development'
    reset, calibration = {}, {}
    model = Path(plan['inputs']['model'])
    for arm, reference in (('original', Path(plan['inputs']['reference'])), ('recovery_R1', REFERENCE)):
        results = {}
        evaluator = None
        for name, original in jobs:
            folder = root/arm/name
            job_path = root/arm/f'{name}.json'
            job_path.parent.mkdir(parents=True, exist_ok=True)
            job = dict(original, output=str(folder), source_reference_sha256=digest(reference))
            save(job_path, job, freeze=True)
            if not complete(folder, job_path, cases[0], len(cases), False):
                wait_for_memory(minimum_memory, 'S03 force calibration')
                if folder.exists():
                    folder.rename(folder.with_name(f'{name}.interrupted.{time.time_ns()}'))
                if evaluator is None:
                    evaluator = replay_evaluator(model, reference)
                with patch.object(sys, 'argv', [sys.argv[0], '--job', str(job_path)]):
                    evaluator()
                if not complete(folder, job_path, cases[0], len(cases), False):
                    raise RuntimeError(f'Incomplete force calibration at {folder}')
            config = read(folder/'run_config.json')
            if config['reference_sha256'] != digest(reference) or config['model_sha256'] != plan['model_sha256']:
                raise ValueError(f'Changed force calibration inputs at {folder}')
            qpos = initial_states(folder/'evaluation/initial_states.npz', cases)
            np.testing.assert_array_equal(qpos, reset.setdefault('qpos', qpos))
            results[job['push_force']] = read(folder/'evaluation/episodes.json')
        calibration[arm] = measured_force_ladder(results)
    save(root/'comparison.json', dict(matched_qpos=True, cases=cases, results=calibration,
                                     frozen_test_force_n=read(S03/'force_selection.json')['selected_force_n']))


def run_development(plan, minimum_memory):
    options = Namespace(reference=REFERENCE, suite='S03', retry_interrupted=True)
    reset = {'qpos': initial_states(Path(plan['inputs']['historical_reset_example']), plan['cases'])}
    completed = {}
    for trial in plan['runs']:
        arm, recipe, number = (trial[key] for key in ('arm', 'recipe', 'round'))
        seed = recipe['seed']
        options.output = OUTPUT/f'round_{number}'
        run = options.output/f's{seed}'/arm
        if not (run/'summary.json').is_file():
            wait_for_memory(minimum_memory, 'S03 development training')
        print(number, *execute(options, arm, recipe), flush=True)
        config = read(run/'run_config.json')
        expected_reference = plan['mapped_reference_sha256'] if arm == 'recovery_R1' else digest(Path(recipe['reference']))
        keys = ('steps', 'std', 'learning_rate', 'shaping', 'eval_start', 'eval_count', 'seed', 'method')
        if (any(config[key] != recipe[key] for key in keys) or config['backend'] != 'cpu'
                or config['reference_sha256'] != expected_reference or config['model_sha256'] != plan['model_sha256']
                or config['checkpoint_interval'] != recipe['interval']):
            raise ValueError(f'S03 development run differs from its frozen inputs: {run}')
        if arm == 'guided' and (config['dataset_sha256'] != digest(Path(recipe['dataset']))
                                or config['bc_updates'] != recipe['bc_updates']):
            raise ValueError(f'S03 development BC input differs at {run}')
        completed[number, seed, arm] = curve(run, plan['steps'], plan['cases'], reset)
        paired = []
        for (r, s, method), mapped in completed.items():
            if method != 'recovery_R1':
                continue
            for control in METHODS.values():
                old = completed.get((r,s,control))
                if old is not None:
                    paired.append(dict(round=r, seed=s, control=control, auc_delta=mapped['auc']-old['auc'],
                                       auc_above_start_delta=mapped['auc_above_start']-old['auc_above_start'],
                                       recovery_confirmation=mapped['confirmation_step'],
                                       control_confirmation=old['confirmation_step']))
        save(OUTPUT/'progress.json', dict(verified_training_arms=len(completed), expected_training_arms=len(plan['runs']),
             curves={f'r{r}_s{s}_{arm}': result for (r,s,arm), result in completed.items()}, comparisons=paired))


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audit-only', action='store_true')
    mode.add_argument('--force-only', action='store_true')
    parser.add_argument('--minimum-memory-kib', type=int, default=5_200_000)
    args = parser.parse_args()
    if args.minimum_memory_kib <= 0:
        parser.error('Available memory threshold must be positive')
    plan = audit()
    cases, jobs = force_jobs()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save(OUTPUT/'protocol.json', dict(plan, force_development_cases=cases, force_development_jobs=jobs), freeze=True)
    print(f"Audited {len(plan['historical_curves'])} archived training runs; "
          f"{len(plan['runs'])} scheduled and {len(jobs)} original force conditions verified", flush=True)
    if args.force_only:
        replay_forces(plan, cases, jobs, args.minimum_memory_kib)
    elif not args.audit_only:
        run_development(plan, args.minimum_memory_kib)


if __name__ == '__main__':
    main()
