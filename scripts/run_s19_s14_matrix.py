"""Reproduce contact-v2 anti-push training with paired source and recovery references."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import subprocess
import sys
from time import time_ns

import numpy as np

from report_s19_cube import convergence
from run_s19_early_cube import wait_for_memory
from summarize_s14_validation import CONDITIONS, PRIMARY, load_evaluation, summarize, validate_runtime
from train_s19_s14 import ARCHIVE, OUTPUT, PARENT, ROOT, SOURCE, digest, stage_transfer


ARCHIVED_RUNS = ARCHIVE/'contact_v2_runs'
EXPERIMENTS = {
    'E24': ('banks', tuple(f'E24_motion_push61k_s{seed}' for seed in (14011, 14012, 14013))),
    'E13': ('single', ('E13_push_training',)),
    'E14': ('position', ('E14_position_reward',)),
    'E15': ('friction_mixture', ('E15_mixture_push',)),
    'E16': ('single', ('E16_budget163k',)),
    'E17': ('warmup', ('E17_critic_warmup',)),
    'E18': ('margin', ('E18_pad_margin',)),
    'E19': ('mixture', ('E19_condition_mixture', 'E19_condition_mixture_s14002', 'E19_condition_mixture_s14003')),
    'E20': ('latched', tuple(f'E20_latched_motion_s{seed}_retry' for seed in (14001, 14002, 14003))),
    'E21': ('banks', tuple(f'E21_motion_push_only_s{seed}' for seed in (14001, 14002, 14003))),
    'E22': ('banks', ('E22_motion_push_budget61k_s14002',)),
    'E23': ('banks', ('E23_motion_push_actor3e4_s14002',)),
}
ARMS = ('original', 'recovery_R1')
STEPS_E24 = (0, 20480, 40960, 61440)
TEST = list(range(154000, 154064))


def load(path):
    return json.loads(path.read_text())


def freeze(path, value):
    value = json.loads(json.dumps(value))
    if path.exists():
        if load(path) != value:
            raise ValueError(f'Frozen report or experiment specification changed: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def run(script, *options, log, minimum_memory=None):
    wait_for_memory(minimum_memory, 'S14')
    with log.open('a') as stream:
        subprocess.run([sys.executable, '-u', str(ROOT/'scripts'/script), *map(str, options)], cwd=ROOT,
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def development(folder, steps, seeds):
    if load(folder/'summary.json')['final_step'] != steps[-1]:
        raise ValueError(f'Training budget has not completed: {folder}')
    with (folder/'robustness_metrics.csv').open() as stream:
        rows = {(int(row['step']), row['condition']): row for row in csv.DictReader(stream)}
    if set(rows) != {(step, condition) for step in steps for condition in CONDITIONS}:
        raise ValueError(f'Training is missing a checkpoint or condition: {folder}')
    points = {}
    for step in steps:
        target = folder/f'step_{step:09d}'
        results = {}
        for condition in CONDITIONS:
            episodes = load(target/f'{condition}_episodes.json')
            if [row['seed'] for row in episodes] != seeds:
                raise ValueError(f'Training evaluation changed the development set: {target}')
            metric = 'success30'
            if condition == 'push960':
                metric = PRIMARY if PRIMARY in rows[step, condition] else 'post_event_success'
            value = sum(row[metric] for row in episodes)
            if not np.isclose(value/len(seeds), float(rows[step, condition][metric])):
                raise ValueError(f'Training metric disagrees with episode evidence: {target}')
            results[condition] = dict(successes=value, cases=len(seeds), metric=metric)
        points[step] = dict(checkpoint=str(target/'params.pkl'), sha256=digest(target/'params.pkl'), results=results)
    return points


def recipe(name, family):
    old = ARCHIVED_RUNS/name
    train = load(old/'run_config.json')
    settings = load(old/'s14_config.json')
    if (train['model_sha256'] != digest(SOURCE/'model.xml') or train['reference_sha256'] != digest(SOURCE/'reference.npz')
            or set(settings['eval_seeds']).intersection(TEST) or tuple(settings['conditions']) != CONDITIONS):
        raise ValueError(f'Historical S14 recipe or split changed: {old}')
    critic = load(old/('critic_warmup_config.json' if family == 'warmup' else 'critic_config.json'))
    workspace = load(old/'workspace_config.json')
    evals = len(STEPS_E24) if name.startswith('E24') else train['evals']
    options = ['--family', family, '--task', 'S07', '--steps', train['steps'], '--evals', evals, '--eval-count', train['eval_count'],
               '--eval-start', train['eval_start'], '--seed', train['seed'], '--std', train['std'],
               '--learning-rate', train['learning_rate'], '--critic-lr', critic['critic_lr'],
               '--pad-shaping', train['pad_shaping'], '--height-weight', train['height_weight'],
               '--workspace-radius', workspace['radius_m'], '--log-training-metrics']
    if family == 'banks':
        options += ['--training-banks', *load(old/'motion_domain_config.json')['order']]
    if family in ('single', 'position', 'warmup', 'margin'):
        options += ['--train-condition', settings['train_condition']]
    if family == 'position':
        position = load(old/'position_reward_config.json')
        options += ['--position-weight', position['weight'], '--position-length', position['length_m']]
    if family == 'friction_mixture':
        distribution = load(old/'mixture_config.json')
        options += ['--mixture-frictions', *distribution['friction_scales'], '--train-condition', distribution['condition']]
    if family == 'warmup':
        options += ['--critic-warmup-steps', critic['warmup_transitions']]
    if family == 'margin':
        options += ['--margin-weight', load(old/'pad_margin_config.json')['weight']]
    return train, settings, options


def train_group(name, group, fit, audit_only, minimum_memory=None):
    family, archives = EXPERIMENTS[name]
    historical, trained = {}, {}
    for old in archives:
        config, settings, options = recipe(old, family)
        seed, budget = config['seed'], config['steps']
        development_seeds = settings['eval_seeds']
        increment = budget//(config['evals']-1)
        old_steps = tuple(range(0, budget+1, increment))
        historical[seed] = development(ARCHIVED_RUNS/old, old_steps, development_seeds)
        if audit_only:
            continue
        steps = STEPS_E24 if name == 'E24' else old_steps
        trained[seed] = {}
        for arm in ARMS:
            directory = group/f's{seed}'/arm
            if not (directory/'summary.json').is_file():
                directory.parent.mkdir(parents=True, exist_ok=True)
                add = ['--fit', fit] if arm == 'recovery_R1' else []
                if (directory/'s19_resume.json').is_file():
                    add.append('--resume')
                elif directory.exists():
                    preserved = directory.with_name(f'{directory.name}.partial.{time_ns()}')
                    directory.rename(preserved)
                    print('PRESERVED', preserved, flush=True)
                print(name, seed, arm, 'TRAIN', flush=True)
                run('train_s19_s14.py', '--output', directory, *options, *add, log=directory.with_suffix('.log'),
                    minimum_memory=minimum_memory)
            actual = load(directory/'run_config.json')
            input_dir = Path(actual['input'])
            associated = SOURCE if arm == 'original' else OUTPUT/'recovery_input'
            if (actual['backend'] != 'cpu' or digest(associated/'reference.npz') != actual['reference_sha256']
                    or input_dir.resolve() != associated.resolve() or actual['model_sha256'] != config['model_sha256']
                    or any(actual[key] != config[key] for key in ('std', 'seed', 'learning_rate', 'steps', 'height_weight'))):
                raise ValueError(f'New training differs from the declared S14 recipe: {directory}')
            if family in ('banks', 'latched'):
                motion = load(directory/'motion_residual_config.json')
                if motion['gate_memory'] != 'episode_running_max' or motion['base_checkpoint_sha256'] != digest(PARENT):
                    raise ValueError(f'The run lost its original frozen parent or the persistent motion gate: {directory}')
            trained[seed][arm] = development(directory, steps, development_seeds)
            freeze(directory/'paired_development.json', trained[seed][arm])
    if not audit_only:
        freeze(group/'development.json', dict(archived_gpu=historical, cpu=trained))
    return historical, trained


def perform_evaluation(output, input_dir, checkpoint=None, motion=False, freeze_at=None, *, minimum_memory=None):
    if checkpoint is not None:
        if digest(Path(checkpoint['checkpoint'])) != checkpoint['sha256']:
            raise ValueError('Evaluation checkpoint differs from the frozen schedule')
    seeds = TEST if freeze_at is None else list(range(140000, 140016))
    conditions = CONDITIONS if freeze_at is None else ('push960',)
    options = ['--input', input_dir, '--output', output, '--eval-start', seeds[0], '--eval-count', len(seeds),
               '--conditions', *conditions, '--resume']
    if checkpoint:
        options += ['--checkpoint', checkpoint['checkpoint']]
    if motion:
        options += ['--motion-residual']
    if freeze_at is not None:
        options += ['--freeze-residual-after-sec', freeze_at]
    if not (output/'summary.json').is_file():
        output.parent.mkdir(parents=True, exist_ok=True)
        run('evaluate_s19_s14.py', *options, log=output.with_suffix('.log'), minimum_memory=minimum_memory)
    config = load(output/'config.json')
    if (config['checkpoint_sha256'] != (checkpoint['sha256'] if checkpoint else None)
            or config['reference_sha256'] != digest(input_dir/'reference.npz')
            or config['model_sha256'] != digest(input_dir/'model.xml')
            or config['freeze_residual_after_sec'] != freeze_at or bool(config['motion_residual']) != motion
            or config['seeds'] != seeds or tuple(config['conditions']) != conditions):
        raise ValueError(f'S14 replay has unexpected weights, reference, model, or gate: {output}')
    if freeze_at is not None:
        cases = load(output/'push960_episodes.json')
        if [row['seed'] for row in cases] != seeds:
            raise ValueError('Feedback diagnostic does not match the original S14 development bank')
        return sum(row[PRIMARY] for row in cases)
    checked, episodes = load_evaluation(output, TEST)
    initial = {}
    for name in CONDITIONS:
        with np.load(output/f'{name}_initial.npz', allow_pickle=False) as states:
            if states['seeds'].tolist() != TEST or not np.isfinite(states['qpos']).all():
                raise ValueError(f'Unexpected paired states: {output}/{name}')
            initial[name] = states['qpos']
    return checked, episodes, initial


def paired_runs(left, right):
    delta = np.asarray(left, float)-np.asarray(right, float)
    rng = np.random.default_rng(14024)
    repeats = rng.integers(delta.shape[0], size=(10000, delta.shape[0]))
    cases = rng.integers(delta.shape[1], size=(10000, delta.shape[1]))
    draws = delta[repeats[:, :, None], cases[:, None, :]].mean(axis=(1, 2))
    return dict(mean_difference=float(delta.mean()), per_seed_difference=delta.mean(axis=1).tolist(),
                paired_two_way_ci95=np.quantile(draws, [.025, .975]).tolist())


def formal(group, fit, historical, trained, minimum_memory=None):
    from freeze_s14_selection import TEST_SEEDS as archived_test_seeds

    for split in ('train', 'valid'):
        labels = load(OUTPUT/f'labels_contact_v2_{split}'/'protocol.json')
        if set(TEST).intersection(labels['seeds']):
            raise ValueError(f'S19 independent cases overlap {split} mapping labels')
    if set(TEST).intersection(archived_test_seeds):
        raise ValueError('S19 independent cases overlap the original S14 validation register')
    path = group/'frozen_test.json'
    freeze(path, dict(seeds=TEST, conditions=CONDITIONS, checkpoints=trained, archived=historical,
                      mapping_fit_sha256=digest(fit), fixed_end_step=STEPS_E24[-1],
                      note='S19 independent comparison; the historical S14 validation set stays sealed'))
    contract = digest(path)
    inputs = dict(original=SOURCE, recovery_R1=OUTPUT/'recovery_input')
    root = group/'independent'
    anchor = None

    def compare(output, input_dir, checkpoint=None, motion=False):
        nonlocal anchor
        if digest(path) != contract:
            raise ValueError('Frozen S14 protocol changed during testing')
        config, cases, states = perform_evaluation(output, input_dir, checkpoint, motion,
                                                  minimum_memory=minimum_memory)
        if anchor is not None:
            expected_config, expected_states = anchor
            validate_runtime(expected_config, config)
            for condition in CONDITIONS:
                np.testing.assert_allclose(states[condition], expected_states[condition], atol=1e-7, rtol=0.)
        else:
            anchor = config, states
        return cases

    histories = {seed: compare(root/'archived_gpu'/f's{seed}', SOURCE, points[STEPS_E24[-1]], True)
                 for seed, points in historical.items()}
    data, thresholds, baselines, gates = {}, {}, {}, {}
    for arm, scene in inputs.items():
        parent = scene/'initialization/params.pkl'
        baselines[arm] = dict(reference=compare(root/arm/'reference', scene),
                              single_parent=compare(root/arm/'single_parent', scene,
                                                    dict(checkpoint=str(parent), sha256=digest(parent))))
        data[arm], thresholds[arm] = {}, {}
        for seed, runs in trained.items():
            data[arm][seed] = {step: compare(root/arm/f's{seed}'/f'step_{step:09d}', scene, runs[arm][step], True)
                               for step in STEPS_E24}
            rates = [np.mean([row[PRIMARY] for row in data[arm][seed][step]['push960']]) for step in STEPS_E24]
            thresholds[arm][seed] = convergence(np.asarray(STEPS_E24), np.asarray(rates), .75)
        first = next(iter(data[arm].values()))[0]
        if any(run[0] != first for run in data[arm].values()):
            raise ValueError('Repeat initial correction no longer reproduces the same frozen parent graph')
        end = [run[STEPS_E24[-1]] for run in data[arm].values()]
        gates[arm] = dict(same_graph=summarize(first, end), single_parent=summarize(baselines[arm]['single_parent'], end))
    differences = {}
    for step in STEPS_E24:
        differences[step] = {}
        for condition in CONDITIONS:
            metric = PRIMARY if condition == 'push960' else 'success30'
            scores = [[[row[metric] for row in data[arm][seed][step][condition]] for seed in trained]
                      for arm in ('recovery_R1', 'original')]
            differences[step][condition] = dict(metric=metric, **paired_runs(*scores))
    freeze(group/'complete.json', dict(test_sha256=contract, baseline_episodes=baselines, paired_episodes=data,
                                      archived_gpu_episodes=histories, thresholds=thresholds, differences=differences, gates=gates))
    mechanism = {}
    for arm, scene in inputs.items():
        mechanism[arm] = {}
        for seed, runs in trained.items():
            end = runs[arm][STEPS_E24[-1]]
            scores = {str(at): perform_evaluation(group/'diagnostics'/arm/f's{seed}_freeze{at:g}', scene,
                                                 end, motion=True, freeze_at=at, minimum_memory=minimum_memory)
                      for at in (3., 10.3)}
            mechanism[arm][seed] = dict(full_feedback=end['results']['push960']['successes'], frozen=scores)
        perturbation = group/'diagnostics'/arm/'half_dt'
        endpoints = [runs[arm][STEPS_E24[-1]]['checkpoint'] for runs in trained.values()]
        if not (perturbation/'summary.json').is_file():
            if perturbation.exists():
                preserved = perturbation.with_name(f'{perturbation.name}.partial.{time_ns()}')
                perturbation.rename(preserved)
                print('PRESERVED', preserved, flush=True)
            run('probe_s14_composite_timestep.py', '--input', scene, '--output', perturbation,
                '--checkpoints', *endpoints, log=perturbation.with_suffix('.log'), minimum_memory=minimum_memory)
        half = load(perturbation/'config.json')
        if (half['seeds'] != list(range(140000, 140016)) or half['timestep'] != .0005
                or [v['path'] for k, v in half['checkpoints'].items() if k.startswith('trained_s')] != endpoints):
            raise ValueError('Half-step sensitivity result differs from the declared checkpoint set')
    freeze(group/'mechanism_complete.json', dict(seeds=list(range(140000, 140016)), results=mechanism,
                                                checkpoint=STEPS_E24[-1], integration_step=.0005))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=EXPERIMENTS, nargs='+', default=list(EXPERIMENTS))
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--minimum-memory-kib', type=int)
    args = parser.parse_args()
    if args.minimum_memory_kib is not None and args.minimum_memory_kib <= 0:
        parser.error('Available memory threshold must be positive')
    fit = OUTPUT/'map_R1/fit.json'
    if not args.audit_only:
        stage_transfer(fit, OUTPUT/'recovery_input')
    for name in args.study:
        group = OUTPUT/'contact_v2'/name
        historical, trained = train_group(name, group, fit, args.audit_only, args.minimum_memory_kib)
        print(name, 'audited historical seeds', list(historical), flush=True)
        if name == 'E24' and not args.audit_only:
            formal(group, fit, historical, trained, args.minimum_memory_kib)


if __name__ == '__main__':
    main()
