"""Reproduce the early cylinder transfer and the original geometry pilot."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import time_ns
from unittest.mock import patch

import numpy as np

from report_s19_cube import convergence, paired
from report_s19_s02 import case_scores
from run_s19_cube_matrix import ROOT, RUNNER, SUITE, TRANSFER_CYLINDER
from run_s19_early_cube import wait_for_memory


SOURCE_MODEL = ROOT/'artifacts/orca_collision_refit/O20_hic53_elliptic/cube.xml'
S19 = SUITE/'S19'
PILOT = ROOT/'artifacts/orca_shape_pilot_20261009'
PILOT_RUNS = S19/'geometry_pilot'
PILOT_CURVES = ('Y05_cylinder_train_smoke', 'Y06_cylinder_shorttrain',
                'Y07_cylinder_lr3e4', 'Y08_cylinder_slip_reward')
PROBES = ('C01_cuboid_zero', 'Y02_cylinder_zero_native', 'Y03_cylinder_transfer')
ZERO_HOLDOUT = 'Y09_holdout_zero'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def script(name, *arguments, minimum_memory=None):
    wait_for_memory(minimum_memory, 'cylinder geometry')
    subprocess.run([str(RUNNER), str(ROOT/'scripts'/name), *map(str, arguments)], cwd=ROOT, check=True)


def archive_config(name):
    path = PILOT/name
    cfg = load(path/'run_config.json')
    if digest(SOURCE_MODEL) != cfg['source_model_sha256'] or digest(Path(cfg['reference'])) != cfg['reference_sha256']:
        raise ValueError(f'Archived geometry pilot inputs changed: {path}')
    return cfg


def mapping(root, task, reference, seed, conditions, minimum_memory=None):
    common = ('--task', task, '--model', SOURCE_MODEL, '--reference', reference)
    label_paths = []
    for split, number, count in (('train', seed, 8), ('valid', seed+100, 4)):
        output = root/f'labels_{split}'
        label_paths.append(output)
        resume = ('--resume',) if (output/'protocol.json').exists() else ()
        if not (output/'complete.json').exists():
            script('s19_cube_retarget.py', *common, '--benchmarks', *conditions, '--seed-start', number,
                   '--count', count, '--force', .15, 3., '--output', output, *resume,
                   minimum_memory=minimum_memory)
    fit = root/'map_R1'
    if not (fit/'fit.json').exists():
        script('fit_s19_cube_retarget.py', *common, '--train', label_paths[0], '--valid', label_paths[1], '--output', fit)
    manifest = load(fit/'fit.json')
    reference_R1 = fit/'recovery_reference.npz'
    if (manifest['task'] != task or manifest['model_sha256'] != digest(SOURCE_MODEL)
            or manifest['source_sha256'] != digest(reference)
            or manifest['methods']['recovery']['ref_sha256'] != digest(reference_R1)):
        raise ValueError(f'Frozen mapping does not match the original scene: {fit}')
    return reference_R1


def formal(minimum_memory=None):
    protocol = load(TRANSFER_CYLINDER/'protocol.json')
    reference = ROOT/protocol['reference']
    for path in (reference, ROOT/protocol['dataset'], SOURCE_MODEL):
        if protocol['frozen_inputs'][str(path.relative_to(ROOT))] != digest(path):
            raise ValueError(f'Frozen transfer cylinder input changed: {path}')
    mapping(S19/'cylinder_transfer', 'cylinder_transfer', reference, 95_400, ('B0_nominal', 'B1_position'),
            minimum_memory)
    options = ('--minimum-memory-kib', minimum_memory) if minimum_memory is not None else ()
    script('run_s19_cylinder_matrix.py', '--study', 'cylinder_transfer', *options)


def probe(name, reference, output, arm):
    import run_orca_shape_pilot as historical
    from s19_ppo_resume import instrument

    if (output/'summary.json').exists():
        return
    if output.exists():
        preserved = output.with_name(f'{output.name}.partial.{time_ns()}')
        output.rename(preserved)
        print('PRESERVED', preserved, flush=True)
    config = archive_config(name)
    evaluate = historical.main
    options = []
    if name == PROBES[-1]:
        checkpoint = Path(config['checkpoint'])
        if arm == 'recovery_R1':
            checkpoint = S19/'cube/s21001/recovery_R1/step_000163840/params.pkl'
            source = load(checkpoint.parent.parent/'run_config.json')
            cube_reference = S19/'cube/map_R1/recovery_reference.npz'
            if (source['method'] != 'residual' or source['seed'] != 21001
                    or source['model_sha256'] != digest(SOURCE_MODEL)
                    or source['reference_sha256'] != digest(cube_reference)):
                raise ValueError('Direct transfer requires the matched remapped cube policy')
            evaluate, _ = instrument(historical.main, (
                ('for key in ("actor_dim", "critic_dim", "arm", "reference_sha256"):',
                 'for dimension in ("actor_dim", "critic_dim"):\n'
                 '            prior.setdefault(dimension, prior["initial_gate"][dimension])\n'
                 '        for key in ("actor_dim", "critic_dim", "arm"):'),
            ))
        elif digest(checkpoint) != config['checkpoint_sha256']:
            raise ValueError('The original cube transfer checkpoint changed')
        options = ['--checkpoint', str(checkpoint)]
    args = ['--shape', config['shape'], '--method', config['method'], '--reference', reference,
            '--output', output, '--eval-start', config['eval_start'], '--eval-count', config['eval_count'],
            '--push-force', config['push_force'], '--seed', config['seed'], *options]
    with patch.object(sys, 'argv', [sys.argv[0], *map(str, args)]):
        evaluate()
    actual = load(output/'run_config.json')
    if actual['model_sha256'] != config['model_sha256']:
        raise ValueError(f'Derived pilot geometry changed: {name}')
    with np.load(output/'step_000000000/initial_states.npz', allow_pickle=False) as left, np.load(
            PILOT/name/'step_000000000/initial_states.npz', allow_pickle=False) as right:
        np.testing.assert_array_equal(left['seeds'], right['seeds'])
        np.testing.assert_allclose(left['qpos'], right['qpos'], atol=1e-7, rtol=0)


def supervision_holdout(minimum_memory=None):
    archived = archive_config(ZERO_HOLDOUT)
    source = Path(archived['reference'])
    fit_file = PILOT_RUNS/'cylinder/map_R1/fit.json'
    fit = load(fit_file)
    if (fit['task'] != 'cylinder_transfer' or fit['source_sha256'] != digest(source)
            or fit['model_sha256'] != digest(SOURCE_MODEL)
            or archived['method'] != 'zero' or archived['steps'] != 0):
        raise ValueError('The supervision comparison requires the frozen cylinder holdout')
    references = dict(original=source, nominal=fit_file.with_name('nominal_reference.npz'),
                      recovery_R1=fit_file.with_name('recovery_reference.npz'))
    for arm, selected in (('nominal', 'nominal'), ('recovery_R1', 'recovery')):
        if digest(references[arm]) != fit['methods'][selected]['ref_sha256']:
            raise ValueError(f'Cylinder supervision reference changed for {arm}')

    seeds = list(range(archived['eval_start'], archived['eval_start']+archived['eval_count']))
    old_point = PILOT/ZERO_HOLDOUT/'step_000000000'
    old_initial = old_point/'initial_states.npz'
    old_scores = case_scores(old_point/'episodes.json', seeds)
    with np.load(old_initial, allow_pickle=False) as old:
        np.testing.assert_array_equal(old['seeds'], seeds)
        archived_qpos = old['qpos']
    root = PILOT_RUNS/'cylinder/zero_supervision_ablation'
    anchor, results = None, {}
    for arm, reference in references.items():
        output = root/arm
        if not (output/'summary.json').is_file():
            script(Path(__file__).name, '--probe', ZERO_HOLDOUT, '--reference', reference,
                   '--output', output, '--arm', arm, minimum_memory=minimum_memory)
        recorded = load(output/'run_config.json')
        summary = load(output/'summary.json')
        checks = ('shape', 'method', 'steps', 'eval_start', 'eval_count', 'seed', 'push_force', 'height_weight',
                  'source_model_sha256', 'model_sha256')
        if (any(recorded[key] != archived[key] for key in checks) or recorded['backend'] != 'cpu'
                or recorded['reference_sha256'] != digest(reference)
                or digest(output/'model.xml') != archived['model_sha256']
                or summary['status'] != 'completed' or summary['actual_steps'] != 0):
            raise ValueError(f'Zero-step cylinder supervision comparison differs from the archive: {output}')
        point = output/'step_000000000'
        episodes = point/'episodes.json'
        scores = case_scores(episodes, seeds)
        if not np.isclose(scores.mean(), summary['last']):
            raise ValueError(f'Cylinder holdout summary differs from the saved episodes: {output}')
        initial = point/'initial_states.npz'
        with np.load(initial, allow_pickle=False) as starts:
            np.testing.assert_array_equal(starts['seeds'], seeds)
            qpos = starts['qpos']
        np.testing.assert_allclose(qpos, archived_qpos, atol=1e-7, rtol=0)
        if anchor is None:
            anchor = qpos
        np.testing.assert_array_equal(qpos, anchor)
        results[arm] = dict(successes=int(scores.sum()), scores=dict(zip(seeds, scores.tolist(), strict=True)),
                            reference_sha256=digest(reference), episodes_sha256=digest(episodes),
                            initial_states_sha256=digest(initial))
    comparison = dict(model_sha256=archived['model_sha256'], fit_sha256=digest(fit_file), seeds=seeds,
                      original_protocol_sha256=digest(PILOT/ZERO_HOLDOUT/'run_config.json'),
                      archived_initial_states_sha256=digest(old_initial),
                      original_outcomes_reproduced=sum(
                          results['original']['scores'][seed] == old
                          for seed, old in zip(seeds, old_scores.tolist(), strict=True)),
                      online_ppo_steps=0, arms=results,
                      recovery_vs_nominal=paired(results['recovery_R1']['scores'], results['nominal']['scores']))
    path = root/'comparison.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(comparison, indent=2)+'\n')
    temporary.replace(path)
    print('Cylinder supervision holdout', {arm: value['successes'] for arm, value in results.items()}, flush=True)


def pilot(minimum_memory=None):
    original = Path(archive_config(PROBES[1])['reference'])
    references = {'cylinder': mapping(PILOT_RUNS/'cylinder', 'cylinder_transfer', original, 93_400,
                                      ('B0_nominal', 'B1_position'), minimum_memory),
                  'cuboid': mapping(PILOT_RUNS/'cuboid', 'cuboid_pilot', original, 95_000,
                                    ('B0_nominal', 'B1_position'), minimum_memory)}
    supervision_holdout(minimum_memory)
    for method in ('original', 'recovery_R1'):
        root = PILOT_RUNS/method
        for name in PROBES:
            target = root/name
            ref = references[archive_config(name)['shape']] if method == 'recovery_R1' else original
            if not (target/'summary.json').is_file():
                script(Path(__file__).name, '--probe', name, '--reference', ref, '--output', target, '--arm', method,
                       minimum_memory=minimum_memory)
        curves, candidates = {}, []
        ref = references['cylinder'] if method == 'recovery_R1' else original
        for name in PILOT_CURVES:
            cfg = archive_config(name)
            path = root/name
            interval = cfg['steps']//(cfg['evals']-1)
            if not (path/'summary.json').exists():
                resume = ('--resume',) if (path/'run_config.json').exists() else ()
                script('train_s19_cube.py', '--task', 'cylinder_transfer', '--method', 'residual',
                       '--model', SOURCE_MODEL, '--reference', ref, '--seed', cfg['seed'], '--std', .7,
                       '--steps', cfg['steps'], '--checkpoint-interval', interval, '--eval-start', cfg['eval_start'],
                       '--eval-count', cfg['eval_count'], '--learning-rate', cfg['learning_rate'], '--shaping', 0.,
                       '--height-weight', cfg['height_weight'], '--output', path, *resume,
                       minimum_memory=minimum_memory)
            with (path/'metrics.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            steps = np.array([int(row['step']) for row in rows])
            np.testing.assert_array_equal(steps, np.arange(0, cfg['steps']+1, interval))
            for step, row in zip(steps, rows, strict=True):
                series = path/f'step_{step:09d}'
                seeds = list(range(cfg['eval_start'], cfg['eval_start']+cfg['eval_count']))
                scores = case_scores(series/'episodes.json', seeds)
                if not np.isclose(scores.mean(), float(row['clean_success30'])):
                    raise ValueError(f'Development score disagrees with episodes: {series}')
                if step:
                    candidates.append((scores.mean(), float(row['mean_hold']), int(step), name))
            curves[name] = convergence(steps, np.array([float(row['clean_success30']) for row in rows]), .75)
        score, hold, step, name = max(candidates, key=lambda row: (row[0], row[1], -row[2]))
        selected = dict(run=name, step=step, development_clean=score, development_mean_hold=hold,
                        checkpoint_sha256=digest(root/name/f'step_{step:09d}'/'params.pkl'))
        result = dict(curves=curves, selected=selected, holdout={})
        for gain, at in ((0., 0), (1., step)):
            output = root/f'heldout_gain{gain:g}'
            if not (output/'complete.json').is_file():
                script('evaluate_s19_cube.py', '--task', 'cylinder_transfer', '--save-initial-states',
                       '--resume', '--run', root/name, '--output', output, '--steps', at,
                       '--benchmarks', 'B0_nominal', '--seed-start', 93000, '--count', 16, '--residual-gain', gain,
                       minimum_memory=minimum_memory)
            stem = f'B0_nominal_step_{at:09d}'
            scores = case_scores(output/f'{stem}.json', list(range(93000, 93016)))
            with np.load(output/f'{stem}_initial.npz', allow_pickle=False) as left, np.load(
                    PILOT/'Y09_holdout_zero/step_000000000/initial_states.npz', allow_pickle=False) as right:
                np.testing.assert_allclose(left['qpos'], right['qpos'], atol=1e-7, rtol=0)
            result['holdout'][str(gain)] = dict(successes=int(scores.sum()), cases=len(scores),
                                                gate_12_of_16=bool(scores.sum() >= 12))
        temporary = root/'pilot_comparison.tmp'
        temporary.write_text(json.dumps(result, indent=2)+'\n')
        temporary.replace(root/'pilot_comparison.json')


def main():
    parser = ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--stage', choices=('pilot', 'formal', 'supervision-holdout'))
    action.add_argument('--probe', choices=(*PROBES, ZERO_HOLDOUT))
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--arm', choices=('original', 'nominal', 'recovery_R1'))
    parser.add_argument('--minimum-memory-kib', type=int)
    args = parser.parse_args()
    if args.minimum_memory_kib is not None and args.minimum_memory_kib <= 0:
        parser.error('Available memory threshold must be positive')
    if args.probe:
        if args.reference is None or args.output is None or args.arm is None:
            parser.error('A pilot probe requires a reference, output and arm')
        if args.arm == 'nominal' and args.probe != ZERO_HOLDOUT:
            parser.error('The nominal supervision control uses the cylinder holdout')
        probe(args.probe, args.reference, args.output, args.arm)
    elif args.stage == 'pilot':
        pilot(args.minimum_memory_kib)
    elif args.stage == 'supervision-holdout':
        supervision_holdout(args.minimum_memory_kib)
    else:
        formal(args.minimum_memory_kib)


if __name__ == '__main__':
    main()
