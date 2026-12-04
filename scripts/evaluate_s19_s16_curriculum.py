"""Compare S16 curriculum checkpoints on the same independent open-hand resets."""

from argparse import ArgumentParser
from pathlib import Path
import pickle

import jax
import numpy as np

from report_s19_cube import convergence, paired
from run_s14_job import event_metrics
from run_s16_curriculum import INCREMENT_RAD, IncrementalControl
from run_s19_guidance_history import digest, read, save
from run_s19_s16_curriculum import DEFAULT_FIT, HISTORY, OUTPUT, ROOT, STUDY, rows_for
from s14_assets import model_assets
from s15_controllers import INITIALIZE, evaluator, make_env, runner
from s15_parallel_native import partition_native


SERIES = {'curriculum': 'Curriculum', 'open': 'Open-start control', 'approach-wide': 'Wide approach'}
METHODS = {'historical': 'ppo', 'ppo': 'ppo', 'residual': 'residual', 'recovery': 'residual'}
METRICS = {'nominal': 'success30', 'push960': 'clean_sustained_post_event_success'}
STEPS = (0, 10240, 20480)
BATCH = 16


def source(arm, row):
    if arm == 'historical':
        return STUDY/'S15'/row['run']
    return (OUTPUT if arm == 'ppo' else OUTPUT/arm)/row['run']


def native_run(arm, phase, rows, seeds):
    row = rows[phase-1]
    run = source(arm, row)
    cfg = read(run/'run_config.json')
    geometry = cfg['geometry_curriculum']
    parent = None if phase == 1 else source(arm, rows[phase-2])/f'step_{STEPS[-1]:09d}/params.pkl'
    inp = Path(cfg['input'])
    model, reference = inp/'model.xml', inp/'reference.npz'
    common = STUDY/'S14/contact_v2_inputs'
    fit = read(DEFAULT_FIT)
    expected_ref = fit['methods']['recovery']['ref_sha256'] if arm == 'recovery' else digest(common/'reference.npz')
    summary = read(run/'summary.json')
    if (cfg['method'] != METHODS[arm] or cfg['steps'] != STEPS[-1] or cfg['s15']['stage'] != 'base'
            or cfg['seed'] != 170101 or cfg['actor_dim'] != 123 or cfg['critic_dim'] != 140
            or geometry['reset_stage'] != row['training_reset'] or geometry['evaluation_resets'] != 'open'
            or geometry['reset_fractions'] != [float(row['lower_fraction']), float(row['upper_fraction'])]
            or geometry['increment_rad'] != (INCREMENT_RAD if METHODS[arm] == 'ppo' else None)
            or geometry['cumulative_online_budget'] != phase*STEPS[-1]
            or geometry['parent_sha256'] != (digest(parent) if parent is not None else None)
            or not geometry['optimizer_reset'] or digest(model) != cfg['model_sha256']
            or cfg['model_sha256'] != digest(common/'model.xml') or digest(reference) != expected_ref
            or cfg['reference_sha256'] != expected_ref or model_assets(model) != cfg['s15']['model_assets_sha256']
            or summary['status'] != 'completed' or summary['final_step'] != STEPS[-1]
            or set(seeds) & set(range(cfg['eval_start'],cfg['eval_start']+cfg['eval_count']))
            or set(seeds) & set(geometry['diagnostic_seeds'])):
        raise ValueError(f'Curriculum checkpoint does not match the frozen stage: {run}')
    return run, cfg, model, reference


def panel(folder, seeds, config, checkpoint, condition, replay):
    folder.mkdir(parents=True, exist_ok=True)
    result = folder/'episodes.json'
    binding = dict(checkpoint_sha256=digest(checkpoint), run_config_sha256=digest(config),
                   condition=condition, seeds=seeds, backend='cpu', batch=BATCH,
                   source_sha256=digest(Path(__file__)), standard_open_reset=True)
    if not result.is_file():
        params = pickle.loads(checkpoint.read_bytes())
        if not all(np.isfinite(value).all() for value in jax.tree_util.tree_leaves(params)):
            raise ValueError(f'Nonfinite policy {checkpoint}')
        episodes, initial = [], []
        for ids, step in replay:
            qpos, raw = jax.device_get(step(params))
            if not np.isfinite(qpos).all() or not all(np.isfinite(value).all() for value in raw.values()):
                raise ValueError(f'Nonfinite S16 replay at {folder}')
            _, batch = runner.summarize(raw, ids)
            if condition == 'push960':
                event_metrics(raw, batch, condition)
            episodes.extend(batch)
            initial.extend(qpos.tolist())
        save(result, dict(binding=binding, initial_qpos=initial, episodes=episodes))
    report = read(result)
    metric = METRICS[condition]
    if (report['binding'] != binding or [row['seed'] for row in report['episodes']] != seeds
            or any(type(row[metric]) is not bool for row in report['episodes'])):
        raise ValueError(f'Incomplete S16 test evidence at {folder}')
    return {row['seed']: int(row[metric]) for row in report['episodes']}, report['initial_qpos']


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=tuple(METHODS), nargs='+', required=True)
    parser.add_argument('--series', choices=tuple(SERIES), nargs='+', default=['curriculum','open'])
    parser.add_argument('--stage', type=int, choices=(1,2,3), nargs='+', default=[1,2,3])
    parser.add_argument('--steps', type=int, choices=STEPS, nargs='+', default=STEPS)
    parser.add_argument('--conditions', choices=tuple(METRICS), nargs='+', default=list(METRICS))
    parser.add_argument('--workers', type=int, choices=(1,2), default=1)
    args = parser.parse_args()
    if jax.default_backend() != 'cpu' or jax.config.jax_default_matmul_precision != 'highest' or jax.config.jax_pmap_shmap_merge:
        raise ValueError('Use the S15 CPU reproduction interpreter and precision')
    if all(series == 'approach-wide' for series in args.series) and args.stage == [3]:
        parser.error('The wide approach archive ends at phase 2')
    for path, expected in read(HISTORY/'provenance.json')['source_sha256'].items():
        if digest(ROOT/path) != expected:
            raise ValueError(f'The archived curriculum has changed: {path}')
    seeds = read(STUDY/'S15/F01_registered/protocol.json')['heldout_seeds']
    output = OUTPUT/'open_holdout'
    comparisons = {}
    for arm in args.arm:
        for series in args.series:
            rows = rows_for(SERIES[series])
            for phase in (i for i in args.stage if i <= len(rows)):
                run,cfg,model,reference = native_run(arm, phase, rows, seeds)
                for condition in args.conditions:
                    mode = 'pure' if METHODS[arm] == 'ppo' else 'residual'
                    env = make_env('S07',model,mode,reference,condition=condition,
                                   pad_shaping=cfg['pad_shaping'],height_weight=cfg['height_weight'])
                    if mode == 'pure':
                        env = IncrementalControl(env)
                    net, _ = INITIALIZE(env,0,.1)
                    batches = [seeds[i:i+BATCH] for i in range(0,len(seeds),BATCH)]
                    replay = [(batch,evaluator(env,net,batch)) for batch in batches]
                    with partition_native(env.native,args.workers):
                        for step in args.steps:
                            path = output/arm/series/f'p{phase}'/condition/f'step_{step:09d}'
                            scores,initial = panel(path,seeds,run/'run_config.json',run/f'step_{step:09d}'/'params.pkl',condition,replay)
                            anchor = output/f'{condition}_initial_qpos.json'
                            save(anchor,initial,freeze=True)
                            comparison = comparisons.setdefault((phase, condition, step),{})
                            comparison[arm,series] = scores
                            print(arm,series,phase,condition,step,sum(scores.values()),'/',len(seeds),flush=True)
    groups, curves = [], {}
    for (phase,condition,step), values in comparisons.items():
        effects = {arm: paired(values[arm,'curriculum'], values[arm,'open']) for arm in args.arm
                   if (arm,'curriculum') in values and (arm,'open') in values}
        matched = {}
        for series in args.series:
            if ('recovery',series) in values and ('residual',series) in values:
                matched[f'recovery_vs_original_reference/{series}'] = paired(values['recovery',series], values['residual',series])
        if ('recovery','open') in values and ('ppo','curriculum') in values:
            matched['recovery_open_vs_ppo_curriculum'] = paired(values['recovery','open'], values['ppo','curriculum'])
        groups.append(dict(phase=phase, cumulative_steps=(phase-1)*STEPS[-1]+step, condition=condition,
                           counts={f'{arm}/{series}': sum(scores.values()) for (arm,series),scores in values.items()},
                           curriculum_minus_open=effects, cross_method=matched))
    if set(args.stage) == {1,2,3} and tuple(args.steps) == STEPS:
        for arm in args.arm:
            for series in args.series:
                phases = range(1,len(rows_for(SERIES[series]))+1)
                for condition in args.conditions:
                    steps, rates = [], []
                    for phase in phases:
                        # Use the previous endpoint once at each shared phase boundary.
                        for step in STEPS if phase == 1 else STEPS[1:]:
                            scores = comparisons[phase, condition, step][arm,series]
                            steps.append((phase-1)*STEPS[-1]+step)
                            rates.append(sum(scores.values())/len(seeds))
                    curves[f'{arm}/{series}/{condition}'] = dict(steps=steps,rates=rates,
                        **convergence(np.asarray(steps),np.asarray(rates),.75))
    label = '-'.join([*args.arm, *args.series, *args.conditions, *map(str,args.stage), *map(str,args.steps)])
    save(output/f'paired_{label}.json',dict(seeds=seeds,panels=groups,convergence=curves))


if __name__ == '__main__':
    main()
