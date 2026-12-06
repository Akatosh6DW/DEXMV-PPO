"""Compare S07 and S08 retargeting with CPU-matched controls and frozen historical panels."""

from argparse import ArgumentParser, Namespace
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from run_s19_cube_matrix import ROOT, SUITE, execute, recipes
from run_s19_early_cube import wait_for_memory
from prepare_hic_orca_object import digest


ARCHIVE = SUITE / 'S07'
STUDY = SUITE / 'S19/S07'
FIT = STUDY / 'map_R1'
EVALUATOR = ROOT / 'scripts/evaluate_s19_cube.py'


def load(path):
    return json.loads(path.read_text())


def freeze(path, packet):
    if path.exists():
        if load(path) != packet:
            raise ValueError(f'Frozen evidence has changed: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(packet, indent=2) + '\n')
    temporary.replace(path)


def counts(path, seeds, task='S07'):
    rows = load(path)
    if [row['seed'] for row in rows] != seeds:
        raise ValueError(f'Unpaired seeds: {path}')
    for row in rows:
        passed = (row['pad_hold_sec'] >= 30. and row['final_valid'] and not row['forbidden']
                  and row['penetration_m'] <= .003)
        if task == 'S08':
            passed = passed and row['initial_penetration_m'] <= .001
        if passed != row['success30']:
            raise ValueError(f'Strict hold criterion disagrees with episode {row["seed"]}: {path}')
    return dict(successes=sum(row['success30'] for row in rows), episodes=len(rows),
                mean_hold_sec=float(np.mean([row['pad_hold_sec'] for row in rows])))


def qpos(path, seeds):
    with np.load(path, allow_pickle=False) as saved:
        states = saved['qpos']
        if saved['seeds'].tolist() != seeds or states.shape != (len(seeds), 24) or not np.isfinite(states).all():
            raise ValueError(f'Test initial states disagree with the cylinder protocol: {path}')
    return states


def historical(protocol, archive=ARCHIVE):
    selection = load(archive/'selection.json')
    selection_hash = digest(archive/'selection.json')
    if (selection['protocol_sha256'] != digest(archive/'protocol.json')
            or digest(archive/'inputs_manifest.json') != protocol['input_manifest_sha256']):
        raise ValueError(f'Archived {archive.name} selection or input manifest changed')
    for path, expected in load(archive/'inputs_manifest.json').items():
        if digest(ROOT/path) != expected:
            raise ValueError(f'Frozen {archive.name} input changed: {path}')
    for item in selection['selected'].values():
        if digest(Path(item['checkpoint'])) != item['sha256']:
            raise ValueError('An archived checkpoint changed after selection')
    jobs = [(bench, name, item) for bench in protocol['benchmarks']
            for name, item in {'reference': None, **selection['selected']}.items()]
    for name, item in selection['selected'].items():
        if item['method'] == 'residual':
            jobs.extend(('A_gain', f'{name}_gain{gain}', item) for gain in ('0', '0.5'))
    jobs.extend(('A_reference', name, None) for name in ('linear', 'uncorrected'))
    if load(archive/'evaluation_complete.json') != dict(jobs=len(jobs), selection_sha256=selection_hash):
        raise ValueError(f'Archived {archive.name} panels do not bind to the selection freeze')
    initial, panels = {}, {}
    for bench, name, item in jobs:
        n = 32 if bench in protocol['benchmarks'][1:] else 64
        seeds = protocol['test_seeds'][:n]
        run = archive/'eval'/bench/name
        config = load(run/'run_config.json')
        if (item and config['checkpoint_sha256'] != item['sha256']) or (not item and config['checkpoint']):
            raise ValueError(f'Archived evaluation used a different policy: {run}')
        cases = run/'step_000000000'
        states = qpos(cases/'initial_states.npz', seeds)
        if bench in initial:
            np.testing.assert_allclose(states, initial[bench], atol=1e-7, rtol=0)
        else:
            initial[bench] = states
        panels.setdefault(bench, {})[name] = counts(cases/'episodes.json', seeds, archive.name)
    return initial, panels


def training_summary(run, arm, recipe, steps, fit):
    config = load(run/'run_config.json')
    summary = load(run/'summary.json')
    for key in ('seed', 'method', 'steps', 'task', 'std', 'learning_rate', 'height_weight', 'shaping'):
        if config[key] != recipe[key]:
            raise ValueError(f'Training config differs from {recipe["task"]} recipe at {key}: {run}')
    reference = fit['methods']['recovery']['ref_sha256'] if arm == 'recovery_R1' else fit['source_sha256']
    if (config['backend'] != 'cpu' or config['model_sha256'] != fit['model_sha256']
            or config['reference_sha256'] != reference or config['training_benchmark'] != 'B0_nominal'
            or config.get('base_checkpoint') or config['pad_shaping'] != 2.
            or config['checkpoint_interval'] != recipe['interval']
            or config['eval_seeds'] != list(range(recipe['eval_start'], recipe['eval_start']+recipe['eval_count']))
            or summary['status'] != 'completed' or summary['final_step'] != steps[-1]):
        raise ValueError(f'Mismatched CPU training budget, inputs, or completion status: {run}')
    if arm == 'guided' and (config['bc_updates'] != recipe['bc_updates']
                            or config['dataset_sha256'] != digest(recipe['dataset'])):
        raise ValueError(f'Mismatched demonstration input or BC budget: {run}')
    with (run/'metrics.csv').open() as stream:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    if [int(row['step']) for row in rows] != steps:
        raise ValueError(f'Incomplete development curve: {run}')
    choice = max(rows[1:], key=lambda r: (r['success30'], r['pad_hold_sec'], r['step']))
    hashes = {str(step): digest(run/f'step_{step:09d}/params.pkl') for step in steps}
    return dict(development=rows, selected_step=int(choice['step']), checkpoints=hashes)


def evaluate(run, out, steps, conditions, seeds, initial, gain=1., *, task='S07', minimum_memory=None, exact_cpu_starts=False):
    saved = out/'protocol.json'
    run_arg = load(saved)['run'] if saved.is_file() else str(run)
    if (ROOT/run_arg).resolve() != run.resolve():
        raise ValueError(f'Cached evaluation belongs to a different training arm: {out}')
    command = [sys.executable, '-u', str(EVALUATOR), '--run', run_arg, '--output', str(out), '--task', task,
               '--seed-start', str(seeds[0]), '--count', str(len(seeds)), '--save-initial-states', '--resume',
               '--residual-gain', str(gain), '--steps', *map(str, steps), '--benchmarks', *conditions]
    if not (out/'complete.json').is_file():
        wait_for_memory(minimum_memory, task)
    subprocess.run(command, cwd=ROOT, check=True)
    data = {}
    for bench in conditions:
        data[bench] = {}
        for step in steps:
            prefix = out/f'{bench}_step_{step:09d}'
            states = qpos(prefix.with_name(f'{prefix.name}_initial.npz'), seeds)
            np.testing.assert_allclose(states, initial[bench], atol=0 if exact_cpu_starts else 1e-7, rtol=0)
            data[bench][str(step)] = counts(prefix.with_suffix('.json'), seeds, task)
    return data


def learning_curve(rows, steps):
    rates = [rows[str(step)]['successes']/rows[str(step)]['episodes'] for step in steps]
    first_confirmed = next((step for step, a, b in zip(steps, rates, rates[1:]) if min(a, b) >= .75), None)
    area = sum((b-a)*(p+q)/2 for a, b, p, q in zip(steps, steps[1:], rates, rates[1:]))
    return dict(success_rates=rates, sustained_75_percent_step=first_confirmed, normalized_auc=area/steps[-1])


def summarize_by_arm(report, seeds, steps, perturbations):
    result = {}
    for arm in ('pure', 'guided', 'original', 'recovery_R1'):
        panels = {str(seed): report[f'{arm}_s{seed}'] for seed in seeds}
        rates = np.asarray([panel['learning_curve']['success_rates'] for panel in panels.values()])
        result[arm] = dict(
            mean_success_by_step=dict(zip(map(str, steps), rates.mean(axis=0).tolist(), strict=True)),
            mean_auc=float(np.mean([panel['learning_curve']['normalized_auc'] for panel in panels.values()])),
            sustained_75_step_by_seed={seed: panel['learning_curve']['sustained_75_percent_step']
                                       for seed, panel in panels.items()},
            robustness={},
        )
        for condition in perturbations:
            outcomes = {}
            for label in ('selected', 'equal_budget'):
                points = [panel['robustness'][condition][str(panel['selected_step'] if label == 'selected' else steps[-1])]
                          for panel in panels.values()]
                trials = [point['successes']/point['episodes'] for point in points]
                outcomes[label] = dict(mean=float(np.mean(trials)), by_training_seed=trials)
            result[arm]['robustness'][condition] = outcomes
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('S07', 'S08'), default='S07')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--minimum-memory-kib', type=int)
    parser.add_argument('--published-history', action='store_true',
                        help='Use released per-case reports and the frozen, GPU-cross-checked CPU resets')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audit-only', action='store_true')
    mode.add_argument('--freeze-only', action='store_true')
    args = parser.parse_args()
    if args.minimum_memory_kib is not None and args.minimum_memory_kib <= 0:
        parser.error('Available memory threshold must be positive')
    archive, study = SUITE/args.task, SUITE/'S19'/args.task
    args.output = args.output or study/'formal'
    protocol = load(archive/'protocol.json')
    if args.published_history:
        from s19_published_history import historical_pad
        initial, archived = historical_pad(protocol, archive)
    else:
        initial, archived = historical(protocol, archive)
    print(f'Archived {args.task} panels audited:', sum(map(len, archived.values())), flush=True)
    if args.audit_only:
        return
    fit_path = study/'map_R1/fit.json'
    reference = fit_path.with_name('recovery_reference.npz')
    fit = load(fit_path)
    if (fit['task'] != args.task or fit['methods']['recovery']['ref_sha256'] != digest(reference)
            or fit['source_sha256'] != digest(archive/'inputs/reference.npz')
            or fit['model_sha256'] != digest(archive/'inputs/model.xml')):
        raise ValueError(f'{args.task} recovery reference differs from the fit')
    jobs = recipes(args.task, protocol['training_seeds'])
    interval = protocol['steps']//(protocol['evals']-1)
    steps = list(range(0, protocol['steps']+1, interval))
    training_root = args.output/'train'
    if args.task == 'S08':
        # Match the absolute paths passed by the shared training matrix.
        training_root = study/'repeats'
    train_args = Namespace(suite=args.task, output=training_root, retry_interrupted=True, reference=reference)
    selection, runs = {}, {}
    for arm, recipe in jobs:
        seed = recipe['seed']
        name = f'{arm}_s{seed}'
        if args.task == 'S07' and arm == 'recovery_R1' and seed == protocol['training_seeds'][0]:
            run = study/'recovery_R1_exact'
        else:
            run = ROOT/train_args.output/f's{seed}'/arm
            if not args.freeze_only:
                print('TRAIN', name, flush=True)
                if not (run/'summary.json').is_file():
                    wait_for_memory(args.minimum_memory_kib, args.task)
                execute(train_args, arm, recipe)
        selection[name] = training_summary(run, arm, recipe, steps, fit)
        runs[name] = arm, run
        freeze(args.output/'train_audit'/f'{name}.json', selection[name])
    selection_path = args.output/'selection.json'
    freeze(selection_path, dict(historical_protocol=digest(archive/'protocol.json'), fit=digest(fit_path),
                                rule='positive development step; success30, mean pad hold, latest step',
                                selected=selection))
    if args.freeze_only:
        print(f'Frozen {args.task} development selection: {selection_path}', flush=True)
        return
    split = digest(selection_path)
    nominal, *perturbations = protocol['benchmarks']
    seeds = protocol['test_seeds']
    report = {}
    settings = dict(task=args.task, minimum_memory=args.minimum_memory_kib, exact_cpu_starts=args.published_history)
    for name, (arm, run) in runs.items():
        print('TEST', name, flush=True)
        if digest(selection_path) != split:
            raise ValueError('Development selection changed after independent evaluation began')
        selected_step = selection[name]['selected_step']
        checkpoints = sorted({steps[-1], selected_step} | ({0} if arm == 'guided' else set()))
        out = args.output/'test'/name
        nominal_out, robust_out = out/'nominal', out/'robust'
        if args.task == 'S08':
            nominal_out = run.parent/f'heldout_{arm}_nominal'
            robust_out = run.parent/f'heldout_{arm}_robust'
        curve = evaluate(run, nominal_out, steps, [nominal], seeds, initial, **settings)[nominal]
        robust = evaluate(run, robust_out, [steps[-1]], perturbations, seeds[:32], initial, **settings)
        additional = [step for step in checkpoints if step != steps[-1]]
        if additional:
            supplement = evaluate(run, out/'robust_selected_and_bc', additional, perturbations, seeds[:32], initial,
                                  **settings)
            for bench in perturbations:
                robust[bench].update(supplement[bench])
        panel = dict(selected_step=selected_step, nominal=curve, robustness=robust,
                     learning_curve=learning_curve(curve, steps))
        if arm in ('original', 'recovery_R1'):
            panel['gain_controls'] = {str(gain): evaluate(run, out/f'gain{gain:g}', [selected_step],
                                                         [nominal], seeds, initial, gain, **settings)[nominal][str(selected_step)]
                                      for gain in (0., .5)}
        report[name] = panel
        freeze(out/'report.json', panel)
    reference_only = {}
    first_seed = protocol['training_seeds'][0]
    for arm in ('original', 'recovery_R1'):
        name = f'{arm}_s{first_seed}'
        _, run = runs[name]
        reference_panels = evaluate(run, args.output/'test'/name/'reference_only_robust',
                                    [0], perturbations, seeds[:32], initial, 0., **settings)
        reference_only[arm] = {nominal: report[name]['gain_controls']['0.0'],
                               **{bench: points['0'] for bench, points in reference_panels.items()}}
    aggregate = summarize_by_arm(report, protocol['training_seeds'], steps, perturbations)
    provenance = {'historical_source': 'released per-case reports and GPU-cross-checked December 4 CPU resets'} if args.published_history else {}
    freeze(args.output/'complete.json', dict(**provenance, steps=steps, select_sha256=split, archive=archived,
                                             cpu=report, averages=aggregate, reference_only=reference_only))


if __name__ == '__main__':
    main()
