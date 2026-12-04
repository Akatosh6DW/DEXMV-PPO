"""Audit completed S07/S08 training and independent nominal replay as it arrives."""

from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

from report_orca_suite import bootstrap_interval
from run_s19_cube_matrix import ROOT, SUITE, recipes
from run_s19_guidance_history import digest, read, save
from run_s19_s07 import counts, historical, learning_curve, qpos, training_summary


ARMS = ('pure', 'guided', 'original', 'recovery_R1')


def training_path(study, task, seed, first_seed, arm):
    if task == 'S07' and seed == first_seed and arm == 'recovery_R1':
        return study/'recovery_R1_exact'
    root = study/'formal/train' if task == 'S07' else study/'repeats'
    return root/f's{seed}'/arm


def read_curve(run, task, panel, seeds, steps, initial):
    cases, starts, scores = {}, {}, {}
    evidence = read(panel/'protocol.json') if (panel/'protocol.json').is_file() else None
    if evidence is not None:
        config = read(run/'run_config.json')
        if (ROOT/evidence['run']).resolve() != run.resolve() or any(evidence[key] != wanted for key, wanted in (
                ('task', task), ('benchmark', ['B0_nominal']), ('seeds', seeds), ('steps', steps),
                ('training_backend', 'cpu'), ('evaluation_backend', 'cpu'), ('save_initial_states', True),
                ('reference_sha256', config['reference_sha256']), ('model_sha256', config['model_sha256']))):
            raise ValueError(f'Independent replay inputs changed at {panel}')
        if not (panel/'metrics.csv').exists():
            return cases, starts, scores
        with (panel/'metrics.csv').open() as stream:
            committed = list(csv.DictReader(stream))
        evaluated = [(row['benchmark'], int(row['step'])) for row in committed]
        if evaluated != [('B0_nominal', step) for step in steps[:len(evaluated)]]:
            raise ValueError(f'Independent replay steps do not form the registered prefix at {panel}')
        pending = zip((step for _, step in evaluated), committed, strict=True)
    else:
        pending = ((step, None) for step in steps)
    for step, metric in pending:
        source = run/f'step_{step:09d}'
        if metric is None:
            episodes, reset = (source/file for file in ('episodes.json', 'initial_states.npz'))
        else:
            prefix = panel/f'B0_nominal_step_{step:09d}'
            episodes, reset = prefix.with_suffix('.json'), prefix.with_name(f'{prefix.name}_initial.npz')
            if evidence['checkpoint_sha256'][str(step)] != digest(source/'params.pkl'):
                raise ValueError(f'Independent outcomes reference different weights at {prefix}')
        starts[step] = qpos(reset, seeds)
        if initial is not None:
            np.testing.assert_allclose(starts[step], initial, atol=1e-7, rtol=0)
        cases[str(step)] = counts(episodes, seeds, task)
        scores[step] = np.array([row['success30'] for row in read(episodes)], dtype=float)
        if metric is not None and not np.isclose(
                float(metric['success30']), cases[str(step)]['successes']/len(seeds)):
            raise ValueError(f'Independent replay score differs from its committed cases at {episodes}')
    return cases, starts, scores


def compare(curves, initials, seeds, steps):
    results = {}
    for control in ARMS[:-1]:
        pairs, paired_seeds = [], []
        for seed in seeds:
            keys = (f'recovery_R1_s{seed}', f'{control}_s{seed}')
            left, right = (curves[key] for key in keys)
            if not all(step in left and step in right for step in steps):
                continue
            for step in steps:
                a, b = (initials[key][step] for key in keys)
                np.testing.assert_array_equal(a, b)
            paired_seeds.append(seed)
            pairs.append(np.stack([left[step]-right[step] for step in steps]))
        if not pairs:
            continue
        delta = np.stack(pairs)
        area = np.trapezoid(delta, steps, axis=1)/steps[-1]
        effects = {'initial': delta[:, 0], 'terminal': delta[:, -1],
                   'auc': area, 'auc_above_initial': area-delta[:, 0]}
        results[control] = dict(seeds=paired_seeds, cases_per_seed=delta.shape[2],
                                effects={name: dict(difference=float(values.mean()),
                                                   crossed_bootstrap_95=bootstrap_interval(values))
                                         for name, values in effects.items()})
    return results


def report(task):
    archive, study = SUITE/task, SUITE/'S19'/task
    protocol_path = archive/'protocol.json'
    plan = read(protocol_path)
    historical_initial, panels = historical(plan, archive)
    selection_path = study/'formal/selection.json'
    selected = read(selection_path)
    fit_path = study/'map_R1/fit.json'
    fit = read(fit_path)
    if (selected['historical_protocol'], selected['fit']) != (digest(protocol_path), digest(fit_path)):
        raise ValueError('The selection uses a different historical protocol or fitted reference')
    seeds = plan['training_seeds']
    steps = list(range(0, plan['steps']+1, plan['steps']//(plan['evals']-1)))
    panels_by_split, initials, scores = ({k: {} for k in ('development', 'independent')} for _ in range(3))
    for arm, recipe in recipes(task, seeds):
        seed = recipe['seed']
        name = f'{arm}_s{seed}'
        run = training_path(study, task, seed, seeds[0], arm)
        verified = training_summary(run, arm, recipe, steps, fit)
        if selected['selected'][name] != verified:
            raise ValueError(f'The selection does not bind to the training weights for {name}')
        config = read(run/'run_config.json')
        if any(digest(ROOT/config[key]) != config[f'{key}_sha256'] for key in ('model', 'reference')):
            raise ValueError(f'The trained model or reference file changed for {name}')
        nominal = (study/'formal/test'/name/'nominal' if task == 'S07'
                   else run.parent/f'heldout_{arm}_nominal')
        for split, folder, resets, old in (
                ('development', run, plan['dev_seeds'], None),
                ('independent', nominal, plan['test_seeds'], historical_initial['B0_nominal'])):
            if split == 'independent' and not (folder/'protocol.json').is_file():
                cases, starts, outcomes = {}, {}, {}
            else:
                cases, starts, outcomes = read_curve(run, task, folder, resets, steps, old)
                if split == 'development':
                    for step, row in zip(steps, verified['development'], strict=True):
                        point = cases[str(step)]
                        if not np.isclose(row['success30'], point['successes']/point['episodes']):
                            raise ValueError(f'Development episode scores differ from the selected run for {name}')
            panels_by_split[split][name] = dict(cases=cases, selected_step=verified['selected_step'])
            if len(cases) == len(steps):
                panels_by_split[split][name]['learning_curve'] = learning_curve(cases, steps)
            initials[split][name], scores[split][name] = starts, outcomes
    for split, data in panels_by_split.items():
        complete = sum('learning_curve' in value for value in data.values())
        print(f'{task} {split}: {complete}/{len(data)} complete nominal curves', flush=True)
    save(study/'formal/verified_progress.json', dict(
        task=task, online_steps=steps, selection_sha256=digest(selection_path),
        archived_eval_panels=sum(map(len, panels.values())), panels=panels_by_split,
        matched_effects={split: compare(scores[split], initials[split], seeds, steps) for split in panels_by_split}))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('S07', 'S08'), required=True)
    report(parser.parse_args().task)


if __name__ == '__main__':
    main()
