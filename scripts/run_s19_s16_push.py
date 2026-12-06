"""Replay S16 random timing, low friction, and three-pulse tests with R1."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

from report_s19_cube import convergence, paired
from run_s15_registered import ROOT, digest, load_frozen
from run_s19_s15_matrix import run as registered_run


SUITE = ROOT/'artifacts/orca_benchmark_suite'
HISTORY = SUITE/'S16'
OUTPUT = SUITE/'S19/S15/S16_push'
FIT = SUITE/'S19/S14/map_R1/fit.json'
REGISTERED = SUITE/'S19/S15/repeats/r1/recovery'
CONTROLS = {'base_residual_s16011': 'base', 'adapt_residual_s16021': 'fixed',
            'S16_A01_random_push_s16021': 'random', 'S16_A06_low_friction_random_s16021': 'random_low'}
ADAPTATION = {'random': 1., 'random_low': .6}
METRICS = ('success30', 'clean_multi_event_success')


def read(path):
    return json.loads(path.read_text())


def script(name, *args):
    subprocess.run([sys.executable, str(ROOT/'scripts'/name), *map(str, args)], cwd=ROOT, check=True)


def cases(directory, row, seeds):
    scores = read(directory/'episodes.json')
    if [e['seed'] for e in scores] != seeds:
        raise ValueError(f'Unexpected test resets: {directory}')
    outcomes = {}
    for key in METRICS:
        if any(type(e[key]) is not bool for e in scores):
            raise ValueError(f'Invalid episode outcome: {directory}/{key}')
        values = {e['seed']: float(e[key]) for e in scores}
        if not np.isclose(sum(values.values())/len(seeds), row[key]):
            raise ValueError(f'Archived metric differs from per-case evidence: {directory}/{key}')
        outcomes[key] = values
    return outcomes


def archived_panels():
    for directory in sorted(HISTORY.glob('A*')):
        if not (directory/'summary.json').is_file():
            continue
        protocol = read(directory/'config.json')
        seeds = protocol['seeds']
        pulses = protocol['pulses']
        force = protocol.get('force_n', 6.)
        expected = [[160, 4, [force, 0, 0]], [320, 4, [0, force, 0]], [480, 4, [-force, 0, 0]]]
        if (protocol['friction_scale'] != .6 or seeds != list(range(seeds[0], seeds[0]+len(seeds)))
                or pulses != expected):
            raise ValueError(f'Unexpected historical compound condition: {directory}')
        rows = read(directory/'summary.json')['rows']
        plans = {row['run']: row for row in rows}
        controllers, initial = {}, None
        for recorded in protocol['runs']:
            name = Path(recorded).name
            item = directory/name
            spec = read(item/'config.json')
            checkpoint = ROOT/spec['checkpoint']
            if spec['checkpoint_sha256'] != digest(checkpoint) or spec['pulses'] != pulses:
                raise ValueError(f'Historical replay changed: {item}')
            values = cases(item, plans[name], seeds)
            with np.load(item/'initial_states.npz', allow_pickle=False) as z:
                np.testing.assert_array_equal(z['seeds'], seeds)
                if initial is None:
                    initial = z['qpos']
                else:
                    np.testing.assert_array_equal(initial, z['qpos'])
            controllers[name] = dict(values=values, online_step=plans[name]['step'])
        yield directory, seeds, force, protocol.get('adaptation_checkpoint_step'), controllers, initial


def archived_push_recipe(source, config):
    recipe = read(source/'random_push_config.json')
    if recipe != config['random_push']:
        raise ValueError(f'Random-push metadata differs between archived copies: {source}')
    if 'training_friction_scale' in recipe:
        return recipe
    # A01 used the original scene friction before the friction-scale option existed.
    legacy_source = 'b9127bf0ac791b587e3a52b68db621bee4d3ce372e8ee567732f71f37c744328'
    if (source.name != 'S16_A01_random_push_s16021' or recipe['source_sha256'] != legacy_source
            or digest(source/'sources/run_s16_random_push.py') != legacy_source):
        raise ValueError(f'Unknown archived friction setting: {source}')
    return dict(recipe, training_friction_scale=1.0)


def bind_variants():
    parent = REGISTERED/'base/step_000163840/params.pkl'
    if not (REGISTERED/'adapt/summary.json').is_file():
        registered_run(load_frozen(), 'recovery', 1, FIT)
    for role, friction in ADAPTATION.items():
        name = next(archive for archive, arm in CONTROLS.items() if arm == role)
        source = SUITE/'S15'/name
        old = read(source/'run_config.json')
        random = archived_push_recipe(source, old)
        if random['training_friction_scale'] != friction or random['onset_steps'] != [100, 500]:
            raise ValueError(f'Timing or friction archive changed: {source}')
        output = OUTPUT/role
        if not (output/'summary.json').is_file():
            if output.exists() and not (output/'s19_resume.json').is_file():
                output.rename(output.with_name(f'{role}.partial.{time.time_ns()}'))
            flags = ('--resume',) if (output/'s19_resume.json').is_file() else ()
            common = [arg for key in ('steps', 'evals', 'eval_start', 'eval_count', 'seed', 'std',
                                      'learning_rate', 'pad_shaping', 'height_weight')
                      for arg in ('--'+key.replace('_', '-'), old[key])]
            script('train_s19_s15.py', '--stage', 'adapt', '--method', 'residual', '--fit', FIT,
                   '--base-checkpoint', parent, '--random-push-friction', friction, '--output', output,
                   '--critic-lr', old['s15']['critic_lr'], *common, *flags)
        current = read(output/'run_config.json')
        keys = ('onset_steps', 'force_n', 'duration_control_steps', 'training_friction_scale',
                'evaluation_push_unchanged')
        if (any(random[k] != current['random_push'][k] for k in keys)
                or current['s15']['parent_sha256'] != digest(parent)
                or read(output/'summary.json')['final_step'] != 20_480):
            raise ValueError(f'New S16 adaptation has the wrong parent or training protocol: {output}')
    return {'base': REGISTERED/'base', 'fixed': REGISTERED/'adapt',
            **{role: OUTPUT/role for role in ADAPTATION}}


def mapped_panel(output, run, force, seeds, step):
    if not (output/'summary.json').exists():
        if output.exists():
            output.rename(output.with_name(f'{output.name}.partial.{time.time_ns()}'))
        options = ('--adapt-step', step) if step is not None else ()
        script('probe_s16_compound_push.py', '--run', run, '--output', output, '--force-n', force,
               '--eval-start', seeds[0], '--eval-count', len(seeds), *options)
    result = read(output/'summary.json')
    config = read(output/'config.json')
    if (result['status'] != 'completed' or len(result['rows']) != 1 or config['seeds'] != seeds
            or config['runs'] != [str(run)] or config['force_n'] != force or config['friction_scale'] != .6):
        raise ValueError(f'Mismatched compound replay: {output}')
    row = result['rows'][0]
    detail = output/run.name
    actual_step = step if step is not None else read(run/'summary.json')['final_step']
    if row['step'] != actual_step or row['checkpoint_sha256'] != digest(run/f'step_{actual_step:09d}'/'params.pkl'):
        raise ValueError(f'Compound replay checkpoint changed: {detail}')
    return cases(detail, row, seeds), detail


def geometric_references():
    from probe_s16_reference_source import main
    from s19_ppo_resume import instrument
    from train_s19_s15 import CONTACT_INPUT, stage_input

    ref = FIT.with_name('recovery_reference.npz')
    fit = read(FIT)
    if (fit['methods']['recovery']['ref_sha256'] != digest(ref)
            or fit['model_sha256'] != digest(CONTACT_INPUT/'model.xml')
            or fit['source_sha256'] != digest(CONTACT_INPUT/'reference.npz')):
        raise ValueError('R1 geometry comparison requires the original contact scene')
    input_dir = OUTPUT/'reference_input'
    stage_input(ref, input_dir)
    evaluate, _ = instrument(main, (('geometric_pose(args.input, args.geometry_probe)',
                                    'geometric_pose(original_input, args.geometry_probe)'),),
                             original_input=CONTACT_INPUT)
    for label, offset in (('D01_reference_source', 0), ('D02_geometry_preload', .035)):
        output = OUTPUT/label
        if (output/'summary.json').exists():
            continue
        if output.exists():
            output.rename(output.with_name(f'{label}.partial.{time.time_ns()}'))
        with patch.object(sys, 'argv', [sys.argv[0], '--input', str(input_dir), '--geometry-probe',
                str(HISTORY/'C01_thumb_height'), '--output', str(output), '--extra-geometry-preload-rad', str(offset)]):
            evaluate()


def development_curves(runs):
    curves = {}
    for role in ('fixed', *ADAPTATION):
        with (runs[role]/'robustness_metrics.csv').open() as stream:
            rows = [row for row in csv.DictReader(stream) if int(row['step']) <= 20_480]
        steps = np.array([int(row['step']) for row in rows])
        np.testing.assert_array_equal(steps, [0, 10_240, 20_480])
        metric = 'clean_sustained_post_event_success'
        scores = np.array([float(r[metric]) for r in rows])
        curves[role] = dict(metric=metric, steps=steps.tolist(), rates=scores.tolist(),
                            convergence=convergence(steps, scores, .75))
    return curves


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    panels = list(archived_panels())
    if args.audit_only:
        print(f'Verified {len(panels)} historical conditions, '
              f'{sum(len(p[4]) for p in panels)} controller panels and '
              f'{sum(len(p[1])*len(p[4]) for p in panels)} episodes')
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    runs = bind_variants()
    result = dict(development=development_curves(runs), compounds={})
    for archive, seeds, force, adapt_step, controllers, initial in panels:
        comparisons = {}
        for name, data in controllers.items():
            control = data['values']
            role = CONTROLS.get(name)
            entry = dict(archived_step=data['online_step'],
                         archived={metric: int(sum(v.values())) for metric, v in control.items()})
            if role:
                targets = [adapt_step if role != 'base' else None]
                if archive.name.startswith('A08') and role != 'base':
                    targets.insert(0, 10_240)
                for step in targets:
                    target = OUTPUT/archive.name/(role if step is None else f'{role}_{step}')
                    values, folder = mapped_panel(target, runs[role], force, seeds, step)
                    with np.load(folder/'initial_states.npz', allow_pickle=False) as reset:
                        np.testing.assert_allclose(reset['qpos'], initial, atol=1e-7, rtol=0)
                    matched = step == targets[-1]
                    metrics = {metric: dict(mapped=int(sum(values[metric].values())),
                                            **(paired(values[metric], control[metric]) if matched else {}))
                               for metric in METRICS}
                    entry['matched' if matched else 'intermediate'] = dict(
                        online_step=data['online_step'] if matched else step, metrics=metrics)
            comparisons[name] = entry
        result['compounds'][archive.name] = dict(cases=len(seeds), force_n=force, controllers=comparisons)
        temp = OUTPUT/'comparison.tmp'
        temp.write_text(json.dumps(result, indent=2)+'\n')
        temp.replace(OUTPUT/'comparison.json')
    geometric_references()


if __name__ == '__main__':
    main()
