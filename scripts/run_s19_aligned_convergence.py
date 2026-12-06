"""Paired S07/S08 zero-start and learning-rate experiments on preregistered resets."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path
import pickle
import subprocess
import sys
from time import monotonic

import numpy as np
from evaluate_s19_pose import ROOT, digest
from report_s19_cube import convergence, paired
from run_s19_pose_matrix import freeze, load
from s19_handoff_provenance import freeze_sources
from s19_fixed_tasks import fixed_env, fixed_evaluator, fixed_scores
from train_orca_matched import initialize_matched
import jax


OUT = ROOT/'S19/new_20261206/aligned_convergence'
BENCHMARKS = ('B0_nominal','B1_position','B2_yaw','B3_friction','B4_mass','B5_push')
TASK_INPUTS = {
    'S07':('435fd22c6ac6b31bc7e1838d5efddd17db473493793a5cf8bf34bbb220c7996d',
           '32e4a7b56ad32d40a831b8a7feacc963d593f48dcb4349d215afc291ba39b900'),
    'S08':('d781641c552b9dad53e4081fe782609cf85dc231bc4174448acc3fb0e83ea2b2',
           'c79e624fc0b28b96875068adeb53d56ba0a86c08b451bd9c9811b33efe1e0adf')}
SEEDS = tuple(range(27401,27406))
GRID = tuple(range(0,20481,2560))


def inputs(task):
    protocol = ROOT/task/'protocol.json'
    fitpath = ROOT/'S19'/task/'map_R1/fit.json'
    fit = load(fitpath)
    model = ROOT/task/'inputs/model.xml'
    refs = {'original':model.with_name('reference.npz'),'recovery':fitpath.with_name('recovery_reference.npz')}
    if ((digest(protocol),digest(fitpath)) != TASK_INPUTS[task] or digest(model) != fit['model_sha256']
            or digest(refs['original']) != fit['source_sha256']
            or digest(refs['recovery']) != fit['methods']['recovery']['ref_sha256']
            or load(protocol)['residual_bound'] != .08):
        raise ValueError(f'Unexpected source files or action scaling for {task}')
    return model,refs,load(protocol)


def panel(task, benchmark, reference, training_seed, case_seeds, weights, directory):
    model = ROOT/task/'inputs/model.xml'
    binding = dict(task=task,benchmark=benchmark,model_sha256=digest(model),reference_sha256=digest(reference),
                   training_seed=training_seed,seeds=case_seeds,batch_size=8,backend=jax.default_backend(),
                   checkpoint_sha256=digest(weights) if weights else None)
    freeze(directory/'binding.json',binding)
    output = directory/'physical_panel.json'
    if output.exists():
        rows = load(output)['episodes']
        if [r['seed'] for r in rows] != case_seeds:
            raise ValueError(f'Incomplete paired panel: {directory}')
        return rows
    env = fixed_env(task,model,'residual',reference,benchmark,audit=True,pad_shaping=2.,height_weight=5.)
    net,params = initialize_matched(env,training_seed,.1)
    if weights:
        params = pickle.loads(weights.read_bytes())
    rows = []
    started = monotonic()
    for first in range(0,len(case_seeds),8):
        batch = case_seeds[first:first+8]
        if task == 'S07' and benchmark == 'B5_push':
            from s15_controllers import evaluator
            evaluate = evaluator(env,net,batch)
        else:
            evaluate = fixed_evaluator(task,env,net,batch)
        initial,traces = jax.device_get(evaluate(params))
        if not np.isfinite(initial).all() or not all(np.isfinite(x).all() for x in traces.values()):
            raise ValueError(f'Nonfinite paired replay in {directory}')
        _,cases = fixed_scores(task,traces,env,batch)
        for i,case in enumerate(cases):
            active = np.asarray(traces['active'][i],bool)
            delta = np.asarray(traces['effective_residual'][i])[active]
            if not delta.size:
                raise ValueError('No active controls in a registered reset')
            case.update(initial_sha256=sha256(initial[i].tobytes()).hexdigest(),
                        applied_rms_rad=float(np.sqrt(np.mean(delta**2))),applied_max_rad=float(np.abs(delta).max()),
                        active_steps=int(active.sum()))
            if not weights and np.any(np.asarray(traces['requested_residual'][i])[active]):
                raise ValueError('The screening policy requested a nonzero residual')
        rows.extend(cases)
        evaluate.clear_cache()
    freeze(output,dict(episodes=rows,elapsed_seconds=monotonic()-started,
                       active_control_steps=sum(r['active_steps'] for r in rows)))
    return rows


def physical_failures(task, rows):
    counts = dict(hold_short=sum(row['pad_hold_sec'] < 30 for row in rows),
                  invalid_at_end=sum(not row['final_valid'] for row in rows),
                  forbidden_contact=sum(bool(row['forbidden']) for row in rows),
                  penetration=sum(row['penetration_m'] > .003 for row in rows))
    if task == 'S08':
        counts['initial_penetration'] = sum(row['initial_penetration_m'] > .001 for row in rows)
    for row in rows:
        success = (row['pad_hold_sec'] >= 30 and row['final_valid'] and not row['forbidden']
                   and row['penetration_m'] <= .003
                   and (task != 'S08' or row['initial_penetration_m'] <= .001))
        if bool(row['success30']) != success:
            raise ValueError(f'Physical records disagree with the {task} success label for seed {row["seed"]}')
    return counts


def screen():
    choices = []
    results = {}
    for task in TASK_INPUTS:
        _,refs,_ = inputs(task)
        for benchmark in BENCHMARKS:
            arms = {arm:panel(task,benchmark,ref,SEEDS[0],list(range(2740000,2740032)),None,
                              OUT/'screen'/task/benchmark/arm) for arm,ref in refs.items()}
            if [r['initial_sha256'] for r in arms['original']] != [r['initial_sha256'] for r in arms['recovery']]:
                raise ValueError('Unpaired screening resets')
            n,m = [sum(r['success30'] for r in rows) for rows in arms.values()]
            results[f'{task}/{benchmark}'] = dict(original=n,recovery=m,cases=32)
            if max(n,m)<=20 and abs(n-m)<=2:
                choices.append((abs(n-m),abs((n+m)/2-12),task,benchmark))
    selected = list(min(choices)[2:]) if choices else None
    freeze(OUT/'selection.json',dict(candidates=results,selected=selected))
    return selected


def train(task, arm, rate, seed):
    model,refs,protocol = inputs(task)
    run = OUT/'train'/task/arm/f'lr_{rate}_s{seed}'
    if not (run/'summary.json').is_file():
        run.parent.mkdir(parents=True,exist_ok=True)
        command = [sys.executable,'-u',str(Path(__file__).with_name('train_s19_cube.py')),
                   '--task',task,'--method','residual','--model',str(model),'--reference',str(refs[arm]),
                   '--seed',str(seed),'--steps','20480','--checkpoint-interval','2560',
                   '--eval-start',str(protocol['dev_seeds'][0]),'--eval-count','8','--std','0.1',
                   '--learning-rate',str(rate),'--shaping','1','--pad-shaping','2','--height-weight','5',
                   '--output',str(run),'--record-training-time']
        if (run/'run_config.json').exists():
            command.append('--resume')
        with run.with_name(run.name+'.train.log').open('a') as log:
            subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
    cfg = load(run/'run_config.json')
    if (cfg['backend']!='cpu' or cfg['seed']!=seed or cfg['model_sha256']!=digest(model)
            or cfg['reference_sha256']!=digest(refs[arm]) or cfg['learning_rate']!=rate
            or cfg['checkpoint_interval']!=2560 or load(run/'summary.json')['final_step']!=20480):
        raise ValueError(f'Unverified registered training: {run}')
    return run


def training_cost(run):
    with (run/'metrics.csv').open() as stream:
        development = list(csv.DictReader(stream))
    if [int(row['step']) for row in development] != list(GRID):
        raise ValueError(f'Incomplete development schedule for {run}')
    epochs = {}
    missing = []
    for step in GRID[1:]:
        path = run/f'step_{step:09d}/ppo_time.json'
        if not path.exists():
            missing.append(step)
            continue
        receipt = load(path)
        seconds = receipt['epoch_training_seconds']
        if receipt['end_step'] != step or not np.isfinite(seconds) or seconds <= 0:
            raise ValueError(f'Invalid Brax clock at {path}')
        epochs[step] = seconds
    return dict(control_steps=GRID[-1], ppo_training_seconds=sum(epochs.values()) if not missing else None,
                epoch_training_seconds=epochs, missing_epoch_clocks=missing,
                development_replay_seconds=sum(float(row['evaluation_sec']) for row in development),
                trainer_elapsed_seconds=load(run/'summary.json')['elapsed_sec'])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs',action='store_true')
    parser.add_argument('--screen-only',action='store_true')
    args = parser.parse_args()
    if jax.default_backend()!='cpu' or jax.config.jax_default_matmul_precision!='highest' or jax.config.jax_pmap_shmap_merge:
        raise ValueError('Use the registered deterministic CPU wrapper')
    for task in TASK_INPUTS:
        inputs(task)
    if args.check_inputs:
        print('Both frozen pad-grasp tasks and reference pairs are available.')
        return
    freeze_sources(OUT, ('run_s19_aligned_convergence.py', 'train_s19_cube.py', 's19_fixed_tasks.py',
                         'orca_s07_env.py', 'orca_s08_env.py', 'orca_s06_env.py', 'run_s05_job.py',
                         'run_s08_job.py', 's15_controllers.py', 's19_ppo_resume.py', 'report_s19_cube.py'))
    selected = screen()
    if args.screen_only:
        return
    task,condition = selected or ('S07','B1_position')
    _,refs,_ = inputs(task)
    test = list(range(2741000,2741064))
    results = {}
    gain = {}
    anchor = None
    for seed in SEEDS:
        by_rate = {}
        for rate in (.0001,.0003):
            metrics = {}
            outcomes = {}
            for arm,ref in refs.items():
                run = train(task,arm,rate,seed)
                points = {}
                outcomes[arm] = {}
                for step in GRID:
                    weight = run/f'step_{step:09d}/params.pkl'
                    rows = panel(task,condition,ref,seed,test,weight,OUT/'heldout'/arm/f'lr_{rate}_s{seed}'/f'step_{step:09d}')
                    reset = [r['initial_sha256'] for r in rows]
                    if anchor is not None and reset != anchor:
                        raise ValueError('Formal reset fingerprints changed')
                    anchor = reset
                    outcomes[arm][step] = {r['seed']:int(r['success30']) for r in rows}
                    points[step] = dict(success=sum(r['success30'] for r in rows),cases=len(rows),
                        applied_rms_rad=float(np.mean([r['applied_rms_rad'] for r in rows])),
                        applied_max_rad=max(r['applied_max_rad'] for r in rows),
                        physical_failures=physical_failures(task, rows))
                y = np.asarray([v['success']/v['cases'] for v in points.values()])
                metrics[arm] = dict(points=points,convergence=convergence(np.asarray(GRID),y,.75),
                    normalized_auc=float(np.trapezoid(y,GRID)/GRID[-1]),
                    zero_adjusted_auc=float(np.trapezoid(y-y[0],GRID)/GRID[-1]))
            metrics['paired_cases'] = {step:paired(outcomes['recovery'][step],outcomes['original'][step])
                                       for step in (0,20480)}
            crossing = {arm:metrics[arm]['convergence']['confirmation_step'] for arm in refs}
            both = all(step is not None for step in crossing.values())
            metrics['steps_to_confirm_75_percent'] = dict(
                original=crossing['original'], recovery=crossing['recovery'],
                recovery_minus_original=crossing['recovery']-crossing['original'] if both else None)
            metrics['normalized_auc_difference'] = metrics['recovery']['normalized_auc']-metrics['original']['normalized_auc']
            metrics['zero_adjusted_auc_difference'] = metrics['recovery']['zero_adjusted_auc']-metrics['original']['zero_adjusted_auc']
            metrics['formal_zero_aligned'] = abs(metrics['paired_cases'][0]['net_difference']) <= .0625
            metrics['online_training'] = {
                arm:training_cost(OUT/'train'/task/arm/f'lr_{rate}_s{seed}') for arm in refs}
            by_rate[str(rate)] = metrics
        results[str(seed)] = by_rate
        contrasts = [v['recovery']['zero_adjusted_auc']-v['original']['zero_adjusted_auc'] for v in by_rate.values()]
        gain[str(seed)] = contrasts[1]-contrasts[0]
    fit = load(ROOT/'S19'/task/'map_R1/fit.json')
    labels = {}
    for split in ('train_label_sha256','validation_label_sha256'):
        for path,expected in fit[split].items():
            directory = ROOT.parents[1]/path
            if digest(directory/'labels.jsonl') != expected:
                raise ValueError('Reference fitting labels changed')
            labels[path] = load(directory/'complete.json')
    costs = {}
    for name in ('screen','heldout'):
        physical = [load(f) for f in (OUT/name).rglob('physical_panel.json')]
        costs[name] = dict(physical_panels=len(physical),active_control_steps=sum(v['active_control_steps'] for v in physical),
                           elapsed_seconds=sum(v['elapsed_seconds'] for v in physical))
    contrasts = {str(rate):{s:results[s][str(rate)]['zero_adjusted_auc_difference'] for s in results} for rate in (.0001,.0003)}
    zeros = dict.fromkeys(results,0.)
    freeze(OUT/'report.json',dict(task=task,benchmark=condition,screening_selected=selected,training_seeds=SEEDS,
           test_seeds=test,steps=GRID,per_seed=results,
           rate_by_reference_interaction=gain,interaction_training_seed_bootstrap=paired(gain,zeros),
           zero_adjusted_auc_by_training_seed={rate:paired(values,zeros) for rate,values in contrasts.items()},
           label_costs=labels,reference_fit_seconds=fit['elapsed_sec'],replay_costs=costs))


if __name__=='__main__':
    main()
