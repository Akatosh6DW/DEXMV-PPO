"""Repeat the original Orca cube, sphere and cuboid three-method comparison."""

from argparse import ArgumentParser
import csv
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from analyze_orca_residual import curve_summary
from run_s19_early_cube import wait_for_memory
from run_s19_guidance_history import ROOT, PLAYGROUND, SOURCE, DATASET, digest, evaluate_steps, read, save
from s19_guidance_scoring import check_trace


ARCHIVE = ROOT/'artifacts/orca_residual'
FAMILIES = ('R05_pilot', 'R06_longer_cube', 'R07_transfer_pilot', 'R08_confirmatory')
SHAPES = ('cube', 'sphere', 'cuboid')
ARMS = ('pure', 'bc', 'residual')
SETTINGS = ('shape', 'seed', 'steps', 'evals', 'eval_start', 'eval_count',
            'learning_rate', 'init_std', 'bound', 'confirmatory')


def read_curve(run, job):
    steps = evaluate_steps(job)
    with (run/'metrics.csv').open() as file:
        rows = list(csv.DictReader(file))
    if [int(row['step']) for row in rows] != steps:
        raise ValueError(f'Incomplete PPO budget at {run}')
    return steps, rows


def curve_result(job, rows):
    summary = curve_summary(rows)
    steps = [int(row['step']) for row in rows]
    scores = [float(row['success30']) for row in rows]
    confirmed = summary['two_eval_75_step']
    onset = steps[steps.index(confirmed)-1] if confirmed is not None else None
    return dict(shape=job['shape'], arm=job['arm'], seed=job['seed'],
                scores=dict(zip(steps, scores)), auc=summary['auc'],
                auc_above_start=summary['auc']-summary['first'], selected_step=summary['best_step'],
                terminal_step=summary['actual_steps'], sustained_75_step=confirmed,
                sustained_75_onset_step=onset)


def verify_episodes(directory, expected):
    actual = read(directory/'step_000000000/episodes.json')
    if any(actual[key] != expected[key] for key in ('seeds', 'hold_sec', 'success30')):
        raise ValueError(f'Archived independent report disagrees at {directory}')


def archive_plan():
    records = {}
    for family in FAMILIES:
        location = ARCHIVE/family
        protocol = read(location/'protocol.json')
        jobs = []
        curves = {}
        for shape, arm, seed in product(protocol['shapes'], protocol['arms'], protocol['seeds']):
            name = f'{shape}_{arm}_seed{seed}'
            run = location/name
            config = read(run/'run_config.json')
            params = {key: config[key] for key in SETTINGS}
            known = dict(shape=shape, seed=seed, steps=protocol['steps'], evals=protocol['evals'],
                         eval_start=protocol.get('eval_start', 100), eval_count=8,
                         learning_rate=protocol['learning_rate'], init_std=.7, bound=.08,
                         confirmatory=protocol['confirmatory'])
            if (params != known or config['arm'] != arm or config['zero'] or config['checkpoint']
                    or Path(config['reference']).resolve() != SOURCE
                    or config['model_sha256'] != digest(run/'model.xml')):
                raise ValueError(f'Unexpected original configuration in {run}')
            if arm == 'bc' and (config['bc_steps'] != 2000 or config['demonstration_loss_weight'] != 1000
                                or config['dataset_sha256'] != digest(DATASET)):
                raise ValueError(f'Original three-way BC regularization is missing in {run}')
            if arm == 'residual' and config['reference_sha256'] != digest(SOURCE):
                raise ValueError(f'The reference was changed in {run}')
            steps, rows = read_curve(run, params)
            seeds = list(range(params['eval_start'], params['eval_start'] + params['eval_count']))
            for step, row in zip(steps, rows):
                point = run/f'step_{step:09d}'
                episodes = read(point/'episodes.json')
                if (not (point/'params.pkl').is_file() or episodes['seeds'] != seeds
                        or len(episodes['success30']) != len(seeds)
                        or len(episodes['hold_sec']) != len(seeds)
                        or np.mean(episodes['success30']) != float(row['success30'])):
                    raise ValueError(f'Original curve, outcomes or policy disagree at {point}')
            job = dict(name=name, archive=str(run), arm=arm, **params)
            jobs.append(job)
            curves[name] = curve_result(job, rows)
        mapped = [dict(job, name=job['name'].replace('_residual_', '_recovery_'), arm='recovery')
                  for job in jobs if job['arm'] == 'residual']
        records[family] = dict(protocol_sha256=digest(location/'protocol.json'), jobs=mapped+jobs,
                               archived_curves=curves,
                               historical_arms=len(jobs), added_arms=len(mapped))

    curves = records[FAMILIES[-1]]['archived_curves']
    original_runs = read(ARCHIVE/FAMILIES[-1]/'analysis.json')['runs']
    original_curves = {f"{row['task']}_{row['arm']}_seed{row['seed']}": row for row in original_runs}
    if original_curves.keys() != curves.keys() or len(original_runs) != len(curves):
        raise ValueError('Original R08 learning curve coverage changed')
    for key, curve in curves.items():
        row = original_curves[key]
        if (curve['selected_step'] != row['best_step'] or curve['terminal_step'] != row['actual_steps']
                or curve['sustained_75_step'] != row['two_eval_75_step']
                or not np.isclose(curve['auc'], row['auc'], rtol=0, atol=1e-12)):
            raise ValueError(f'Reconstructed development curve differs from the original R08 report: {key}')
    heldout = read(ARCHIVE/'R09_heldout/results.json')
    expected = {(shape, arm, seed, kind) for shape, arm, seed, kind in
                product(SHAPES, ARMS, range(3), ('selected', 'terminal'))}
    actual = {(row['task'], row['arm'], row['seed'], row['kind']) for row in heldout}
    seeds = list(range(2000, 2032))
    if actual != expected or len(actual) != len(heldout):
        raise ValueError('Historical R09 replay coverage differs from the protocol')
    for row in heldout:
        path = ROOT/row['evaluation']
        key = f"{row['task']}_{row['arm']}_seed{row['seed']}"
        step = curves[key][f"{row['kind']}_step"]
        if row['seeds'] != seeds:
            raise ValueError('Historical R09 initial states changed')
        verify_episodes(path, row)
        config = read(path/'run_config.json')
        expected_weight = ARCHIVE/FAMILIES[-1]/key/f'step_{step:09d}'/'params.pkl'
        if ((ROOT/config['checkpoint']).resolve() != expected_weight
                or row['checkpoint_step'] != step
                or (config['shape'], config['arm'], config['seed']) != (row['task'], row['arm'], row['seed'])):
            raise ValueError(f'Original checkpoint identity differs at {path}')
    controls = read(ARCHIVE/'R10_controls/results.json')
    expected_controls = {f'prior_{shape}' for shape in SHAPES}
    expected_controls.update(f'repeat_cube_{arm}_seed0' for arm in ARMS)
    if {row['name'] for row in controls} != expected_controls or len(controls) != len(expected_controls):
        raise ValueError('Historical R10 control coverage differs from the protocol')
    for control in controls:
        path = ROOT/control['evaluation']
        episodes = read(path/'step_000000000/episodes.json')
        if episodes['seeds'] != seeds or read(path/'summary.json') != control['summary']:
            raise ValueError('Historical R10 repeat evidence changed')
    r11 = ARCHIVE/'R11_candidate_repeat'
    final_repeat = read(r11/'run_config.json')
    expected_weight = ARCHIVE/FAMILIES[-1]/'cuboid_residual_seed1/step_000655360/params.pkl'
    r11_cases = read(r11/'step_000000000/episodes.json')
    if ((final_repeat['shape'], final_repeat['arm'], final_repeat['seed']) != ('cuboid', 'residual', 1)
            or (ROOT/final_repeat['checkpoint']).resolve() != expected_weight
            or r11_cases['seeds'] != seeds
            or len(r11_cases['success30']) != len(seeds)):
        raise ValueError('R11 no longer points to the historical cuboid policy')
    return dict(families=records, heldout_seeds=seeds, historical_R09_panels=len(heldout),
                historical_R10_panels=len(controls), historical_R11=str(r11),
                fixed_reference_transfer_from_cube=True)


def run_training(job, destination, reference, backend, minimum_memory):
    folder = destination/job['name']
    config = read(Path(job['archive'])/'run_config.json')
    expected = {key: job[key] for key in SETTINGS}
    arm = 'residual' if job['arm'] == 'recovery' else job['arm']
    if not (folder/'summary.json').is_file():
        wait_for_memory(minimum_memory, 'R05–R11 training')
        args = dict(expected, arm=arm, reference=reference, output=folder)
        args.pop('confirmatory')
        if arm == 'bc':
            args.update(dataset=DATASET, bc_steps=config['bc_steps'],
                        demo_weight=config['demonstration_loss_weight'])
        cmd = [sys.executable, '-u', str(ROOT/'scripts/s19_residual_history_entry.py'),
               *(f'--{key.replace("_", "-")}={value}' for key, value in args.items())]
        if job['confirmatory']:
            cmd.append('--confirmatory')
        if (folder/'s19_resume_recipe.json').is_file():
            cmd.append('--resume-s19')
        elif folder.exists():
            folder.rename(folder.with_name(f'{folder.name}.before_manifest.{time.time_ns()}'))
        print('TRAIN', destination.name, job['name'], job['steps'], flush=True)
        with (destination/f"{job['name']}.log").open('a') as log:
            subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(PLAYGROUND)),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    current = read(folder/'run_config.json')
    if (current['arm'] != arm or any(current[key] != value for key, value in expected.items())
            or current['backend'] != backend
            or current['model_sha256'] != config['model_sha256']
            or read(folder/'env_config.json') != read(Path(job['archive'])/'env_config.json')
            or (arm == 'residual' and current['reference_sha256'] != digest(reference))
            or (arm == 'bc' and current['demonstration_loss_weight'] != config['demonstration_loss_weight'])):
        raise ValueError(f'S19 changed a historical setting at {folder}')


def analyze_training(study, directory):
    summary = {}
    initial = {}
    for job in study['jobs']:
        path = directory/job['name']
        steps, rows = read_curve(path, job)
        seeds = list(range(job['eval_start'],job['eval_start']+job['eval_count']))
        for step, row in zip(steps, rows):
            point = path/f'step_{step:09d}'
            episodes = read(point/'episodes.json')
            if episodes['seeds'] != seeds:
                raise ValueError(f'Unexpected development cases at {point}')
            with np.load(point/'trajectories.npz', allow_pickle=False) as data:
                reset = data['initial_qpos']
                np.testing.assert_array_equal(initial.setdefault(job['shape'], reset), reset)
                np.testing.assert_allclose(check_trace(data, episodes).mean(), float(row['success30']))
        summary[job['name']] = curve_result(job, rows)
    effects = []
    for name, result in summary.items():
        if result['arm'] != 'recovery':
            continue
        for arm in ARMS:
            control = summary[name.replace('_recovery_',f'_{arm}_')]
            effects.append(dict(recovery=name, control=arm, auc_delta=result['auc']-control['auc'],
                                auc_above_start_delta=result['auc_above_start']-control['auc_above_start'],
                                recovery_75_step=result['sustained_75_step'],
                                control_75_step=control['sustained_75_step'],
                                recovery_75_onset_step=result['sustained_75_onset_step'],
                                control_75_onset_step=control['sustained_75_onset_step']))
    save(directory/'comparison.json', dict(curves=summary, matched_development_resets=True, pairs=effects))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fit', type=Path)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--minimum-memory-kib', type=int)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    experiment = archive_plan()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    for k,v in experiment['families'].items():
        print('AUDITED', k, v['historical_arms'], v['added_arms'], flush=True)
    if args.audit_only:
        save(root/'archival_coverage.json', experiment)
        return
    if args.fit is None:
        parser.error('--fit is required for training')
    backend = subprocess.check_output([sys.executable, '-c', 'import jax; print(jax.default_backend())'],
                                      text=True).strip()
    if backend != args.backend:
        raise RuntimeError(f'Expected {args.backend}, but JAX is using {backend}')
    fit = read(args.fit/'fit.json')
    mapped = (args.fit/'recovery_reference.npz').resolve()
    if (fit['task'] != 'early_cube' or fit['source_sha256'] != digest(SOURCE)
            or fit['methods']['recovery']['ref_sha256'] != digest(mapped)):
        raise ValueError('Transfer requires the fitted 36 mm cube video reference')
    save(root/'experiment.json', dict(experiment, training_backend=backend, fit_sha256=digest(args.fit/'fit.json'),
                                      mapped=str(mapped), mapped_sha256=digest(mapped)), freeze=True)
    for family, study in experiment['families'].items():
        destination = root/family
        destination.mkdir(exist_ok=True)
        for job in study['jobs']:
            run_training(job, destination, mapped if job['arm']=='recovery' else SOURCE,
                         backend, args.minimum_memory_kib)
        analyze_training(study, destination)
    runner = ROOT/'scripts/evaluate_s19_residual_history.py'
    for panel in ('R09', 'R10', 'R11'):
        wait_for_memory(args.minimum_memory_kib, 'R05–R11 independent replay')
        subprocess.run([sys.executable, '-u', str(runner), '--output', str(root),
                        '--fit', str(args.fit), '--panel', panel],
                       cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(PLAYGROUND)), check=True)


if __name__ == '__main__':
    main()
