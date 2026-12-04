"""Verify F01's completed GPU runs and report paired convergence by training seed."""

from argparse import ArgumentParser
import csv
from itertools import product
from pathlib import Path

import numpy as np

from report_orca_suite import bootstrap_interval
from report_s19_cube import paired
from run_s19_f01_dataset import F01, archive_plan
from run_s19_guidance_history import digest, read, save


ARMS = ('mapped_bc', 'bc', 'scratch')
STEPS = np.arange(0, 1_310_721, 81_920)
THRESHOLD = .8
HORIZON = int(STEPS[-1])


def verify_training(path, seed, arm, recorded, protocol, manifest):
    actual = read(path/'run_config.json')
    original_arm = 'scratch' if arm == 'scratch' else 'bc'
    archived_path = F01/f'{original_arm}_seed{seed}'
    archived = read(archived_path/'run_config.json')
    keys = ('seed', 'arm', 'steps', 'evals', 'eval_start', 'eval_count', 'init_std',
            'learning_rate', 'bc_steps', 'demo_weight', 'model_sha256', 'confirmatory')
    recipe = read(path/'immutable_recipe.json')
    dataset_key = 'mapped_dataset_sha256' if arm == 'mapped_bc' else 'original_dataset_sha256'
    if (any(actual[name] != archived[name] for name in keys)
            or read(path/'env_config.json') != read(archived_path/'env_config.json')
            or digest(path/'model.xml') != archived['model_sha256']
            or recipe['dataset_sha256'] != protocol[dataset_key]
            or recipe['backend'] != protocol['backend']):
        raise ValueError(f'Unexpected F01 training protocol in {path}')
    with (path/'metrics.csv').open() as file:
        rows = [{k:float(v) for k,v in row.items()} for row in csv.DictReader(file)]
    if rows != recorded['rows']:
        raise ValueError(f'The committed curve is stale at {path}')
    np.testing.assert_array_equal([row['step'] for row in rows], STEPS)
    for step, row in zip(STEPS, rows, strict=True):
        root = path/f'step_{step:09d}'
        cases = read(root/'episodes.json')
        if (cases['seeds'] != manifest['curve_seeds'] or not (root/'params.pkl').is_file()
                or len(cases['hold_sec']) != len(cases['seeds'])):
            raise ValueError(f'Unexpected curve evidence at {root}')
        hold = np.asarray(cases['hold_sec'])
        np.testing.assert_allclose(np.mean(hold >= 30.), row['success30'], rtol=0, atol=1e-10)
        np.testing.assert_allclose(hold.mean(), row['mean_hold'], rtol=0, atol=1e-5)

    values = np.asarray([row['success30'] for row in rows])
    achieved = np.flatnonzero((values[:-1] >= THRESHOLD) & (values[1:] >= THRESHOLD))
    onset = int(STEPS[achieved[0]]) if achieved.size else None
    confirmed = int(STEPS[achieved[0]+1]) if achieved.size else None
    after = values[achieved[0]+1:] if achieved.size else np.array([])
    below_threshold = np.flatnonzero(values < THRESHOLD)
    tail_start = int(below_threshold[-1])+1 if below_threshold.size else 0
    tail_confirmed = int(STEPS[tail_start+1]) if tail_start+1 < len(STEPS) else None
    selected = int(max(rows, key=lambda row:(row['success30'],row['mean_hold'],-row['step']))['step'])
    auc = float(np.trapezoid(values,STEPS)/HORIZON)
    if (selected != recorded['selected_step'] or onset != recorded['convergence_onset_step']
            or confirmed != recorded['convergence_confirmed_step']
            or not np.isclose(auc, recorded['normalized_auc'])):
        raise ValueError(f'Committed convergence or selection does not match the curve at {path}')
    return dict(selected_step=selected, terminal_step=HORIZON, initial=float(values[0]),
                terminal=float(values[-1]), normalized_auc=auc, auc_above_initial=auc-float(values[0]),
                onset_step=onset, confirmed_step=confirmed, censored=confirmed is None,
                confirmed_through_budget_step=tail_confirmed,
                later_checkpoints_below_80=int((after<THRESHOLD).sum()) if achieved.size else None,
                lowest_rate_after_confirmation=float(after.min()) if achieved.size else None)


def verify_heldout(path, step, saved, seeds):
    weight = path/f'step_{step:09d}'/'params.pkl'
    folder = path/f'heldout_step_{step:09d}'
    report = read(folder/'report.json')
    if (step != saved['step'] or saved['checkpoint_sha256'] != digest(weight)
            or Path(report['checkpoint']) != weight.parent.resolve() or report['seeds'] != seeds
            or not report['no_auto_reset'] or not report['independent_counter_matches']):
        raise ValueError(f'Unexpected F01 test recipe at {folder}')
    with np.load(folder/'trajectories.npz', allow_pickle=False) as trace:
        finite = np.isfinite(trace['qpos']).all(-1) & np.isfinite(trace['qvel']).all(-1)
        valid = (trace['alive'] & finite & (trace['released'] > 0) & (trace['forbidden'] == 0)
                 & (trace['thumb'] > 0) & (trace['contacts'] >= 2)
                 & (trace['cube_z'] > trace['spawn_z']-.01))
        if valid.shape != (len(seeds),800):
            raise ValueError(f'Unexpected F01 trace dimensions at {folder}')
        np.testing.assert_array_equal(valid,trace['independent_valid'])
        current = best = np.zeros(len(seeds),dtype=int)
        for frame in valid.T:
            current = np.where(frame,current+1,0)
            best = np.maximum(best,current)
        success = best >= 600
        np.testing.assert_allclose(best*.05,report['hold_sec'],rtol=0,atol=1e-4)
        np.testing.assert_allclose(best*.05,trace['hold'].max(axis=1),rtol=0,atol=1e-4)
        np.testing.assert_array_equal(success,saved['success30'])
    if int(success.sum()) != saved['successes'] or float(success.mean()) != report['success30']:
        raise ValueError(f'Unexpected F01 outcome count at {folder}')
    return success.astype(float)


def summarize_effects(new, controls, heldout_seeds):
    pairs = []
    for seed,left in sorted(new.items()):
        if seed not in controls:
            continue
        right = controls[seed]
        if left['training']['terminal_step'] != right['training']['terminal_step']:
            raise ValueError('Paired runs use different total PPO budgets')
        train, original = left['training'], right['training']
        a,b = train['confirmed_step'], original['confirmed_step']
        tail_a = train['confirmed_through_budget_step']
        tail_b = original['confirmed_through_budget_step']
        cases = lambda values: dict(zip(heldout_seeds,values.tolist(),strict=True))
        endpoint = paired(cases(left['terminal']), cases(right['terminal']))
        pairs.append(dict(seed=seed, mapped_confirmation=a, control_confirmation=b,
                          confirmation_step_difference=a-b if a is not None and b is not None else None,
                          mapped_confirmation_through_budget=tail_a,
                          control_confirmation_through_budget=tail_b,
                          auc_delta=train['normalized_auc']-original['normalized_auc'],
                          zero_adjusted_auc_delta=train['auc_above_initial']-original['auc_above_initial'],
                          mapped_later_checkpoints_below_80=train['later_checkpoints_below_80'],
                          control_later_checkpoints_below_80=original['later_checkpoints_below_80'],
                          matched_terminal=endpoint,
                          selected=dict(mapped_step=train['selected_step'], control_step=original['selected_step'],
                                        paired=paired(cases(left['selected']),cases(right['selected'])))))
    seeds = [row['seed'] for row in pairs]
    if not seeds:
        return dict(available_training_seeds=[], pairs=[])
    terminal = np.stack([new[seed]['terminal']-controls[seed]['terminal'] for seed in seeds])
    auc = np.asarray([row['auc_delta'] for row in pairs])
    adjusted = np.asarray([row['zero_adjusted_auc_delta'] for row in pairs])
    rng = np.random.default_rng(9410)
    indices = rng.integers(0,len(seeds),size=(10000,len(seeds))) if len(seeds) > 1 else None
    def interval(values):
        return np.quantile(values[indices].mean(axis=1),[.025,.975]).tolist() if indices is not None else None

    def restricted_confirmation(mapped_field, control_field):
        mapped = np.asarray([HORIZON if row[mapped_field] is None else row[mapped_field] for row in pairs])
        control = np.asarray([HORIZON if row[control_field] is None else row[control_field] for row in pairs])
        return dict(mapped_count=sum(row[mapped_field] is not None for row in pairs),
                    control_count=sum(row[control_field] is not None for row in pairs),
                    difference_mean_steps=float((mapped-control).mean()),
                    difference_seed_bootstrap_95=interval(mapped-control))

    return dict(available_training_seeds=seeds, pairs=pairs, mean_auc_delta=float(auc.mean()),
                auc_seed_bootstrap_95=interval(auc), mean_zero_adjusted_auc_delta=float(adjusted.mean()),
                zero_adjusted_auc_seed_bootstrap_95=interval(adjusted), mean_terminal_delta=float(terminal.mean()),
                terminal_crossed_bootstrap_95=bootstrap_interval(terminal) if len(seeds)>1 else None,
                mapped_confirmed=sum(row['mapped_confirmation'] is not None for row in pairs),
                control_confirmed=sum(row['control_confirmation'] is not None for row in pairs),
                restricted_first_confirmation=restricted_confirmation('mapped_confirmation', 'control_confirmation'),
                restricted_confirmation_through_budget=restricted_confirmation(
                    'mapped_confirmation_through_budget', 'control_confirmation_through_budget'))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.matrix.resolve()
    protocol = read(root/'protocol.json')
    archive = archive_plan()
    if any(protocol[k] != value for k,value in archive.items()):
        raise ValueError('F01 matrix does not bind the historical protocol')
    manifest = read(F01/'manifest.json')
    completed = read(root/'progress.json')
    expected = {f'{arm}_seed{seed}':(arm,seed) for arm,seed in product(ARMS,manifest['training_seeds'])}
    if not completed.keys() <= expected.keys():
        raise ValueError('Unexpected F01 arms in committed progress')
    audited = {arm:{} for arm in ARMS}
    for name,run in completed.items():
        arm,seed = expected[name]
        path = root/name
        training = verify_training(path,seed,arm,run['training'],protocol,manifest)
        audited[arm][seed] = dict(training=training, **{
            kind:verify_heldout(path,training[f'{kind}_step'],run['heldout'][kind],manifest['heldout_seeds'])
            for kind in ('selected','terminal')})
    results = {arm:summarize_effects(audited['mapped_bc'],audited[arm],manifest['heldout_seeds'])
               for arm in ('bc','scratch')}
    report = dict(expected_arms=len(expected), completed_arms=len(completed), backend=protocol['backend'],
                  heldout_cases_per_checkpoint=len(manifest['heldout_seeds']), comparisons=results,
                  missing=sorted(expected.keys()-completed.keys()), protocol_sha256=digest(root/'protocol.json'))
    save(args.output,report)
    print(report['completed_arms'], {arm:d['available_training_seeds'] for arm,d in results.items()})


if __name__ == '__main__':
    main()
