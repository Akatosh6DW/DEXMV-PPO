"""Train and independently replay the S09 phase-BC and 163,840-step PPO chains."""

from argparse import ArgumentParser
from pathlib import Path
import pickle
import sys
from time import time_ns
from unittest.mock import patch

import jax
import jax.numpy as jp
import numpy as np

from collect_s19_s09_matched_demos import ARMS, MODEL, OUTPUT as DEMOS, SUITE
from report_s19_cube import convergence, paired
from report_s19_pose import verify_episodes
from run_s09_bc_conditioned import ModeConditionedGrasp
import run_s09_bc_phase_curriculum as bc
import run_s09_bc_repair as repair
import run_s09_bc_trust as trust
import run_s09_job as runner
from run_s19_guidance_history import digest, read, save
from s19_ppo_resume import instrument


HISTORY = SUITE/'S09/bc_repair'
OUTPUT = SUITE/'S19/S09/phase_bc'
SEEDS = (13101,13102,13103)
STEPS = (0,40960,81920,122880,163840)


def recipe(seed, stage):
    name = (f'I{26+SEEDS.index(seed)}_phase_s{seed}' if stage == 'bc' else f'I{29+SEEDS.index(seed)}_long_s{seed}')
    source = HISTORY/name
    cfg = read(source/'run_config.json')
    expected = 0 if stage == 'bc' else STEPS[-1]
    if (cfg['seed'] != seed or cfg['method'] != 'guided' or cfg['steps'] != expected
            or cfg['env_config']['observation_variant'] != 'initial_pose_mode_onehot_95_101'
            or (stage == 'bc' and (cfg['bc_updates'] != 40000 or cfg['checkpoint']))):
        raise ValueError(f'Archived phase BC/PPO recipe changed: {source}')
    options = ['--input',cfg['input'],'--method','guided','--allow-cpu']
    for key in ('steps','evals','eval_count','eval_start','eval_batch','seed','std','learning_rate','orientation',
                'approach_weight','coverage_weight','bc_updates'):
        options.extend(('--'+key.replace('_','-'),str(cfg[key])))
    return source,cfg,options


def train(arm, seed, stage):
    source,cfg,options = recipe(seed,stage)
    data = DEMOS/'matched'/arm/'trajectories.npz'
    coverage = read(DEMOS/'coverage.json')
    manifest = read(data.with_name('dataset_manifest.json'))
    if (not coverage['ready_for_bc'] or coverage['matched_dataset_sha256'][arm] != digest(data)
            or manifest['seeds'] != coverage['training']+coverage['validation']
            or manifest['train_episodes'] != len(coverage['training'])):
        raise ValueError('The phase comparison requires identical demonstration resets and split sizes')
    output = OUTPUT/arm/f's{seed}'/stage
    parent = None
    entry = bc.main
    if stage == 'ppo':
        settings = read(source/'trust_config.json')
        if (settings['teacher_kl_weight'] or not settings['conditioned']
                or digest(Path(cfg['checkpoint'])) != cfg['checkpoint_sha256']):
            raise ValueError('Archived stage uses a different initialization or PPO objective')
        parent = output.parent/'bc/step_000000000/params.pkl'
        options += ['--checkpoint',str(parent),'--conditioned','--trust-std',str(settings['initial_std_override'])]
        entry = trust.main
    finished = output/'summary.json'
    binding = dict(recipe_sha256=digest(source/'run_config.json'), teacher_sha256=digest(data),
                   parent_sha256=digest(parent) if parent is not None else None, stage=stage,
                   wrapper_sha256=digest(Path(__file__)), arm=arm, seed=seed)
    if not finished.is_file():
        if output.exists():
            output.rename(output.with_name(f'{output.name}.interrupted.{time_ns()}'))
        repaired, _ = instrument(repair.main, (
            ('    root = runner.ROOT / "artifacts/orca_benchmark_suite/S09/bc_repair"','    root = destination'),
        ),destination=OUTPUT)
        with (patch.object(repair,'main',repaired), patch.object(sys,'argv',[
                sys.argv[0],*options,'--dataset',str(data),'--output',str(output)])):
            entry()
        save(output/'s19_protocol.json',binding,freeze=True)
    result = read(finished)
    actual = read(output/'run_config.json')
    if (result['status'] != 'completed' or result['final_step'] != cfg['steps']
            or read(output/'s19_protocol.json') != binding or actual['backend'] != 'cpu'
            or any(actual[k]!=cfg[k] for k in ('seed','steps','eval_start','eval_count','std','learning_rate','env_config'))):
        raise ValueError(f'New training differed from the matched phase protocol: {output}')


def replay(arm, seed):
    _,config,_ = recipe(seed,'ppo')
    plan_path = HISTORY/'confirmation_01/plan.json'
    plan = read(plan_path)
    count, start = plan['eval_count'], plan['eval_start']
    ids = list(range(start,start+count))
    batch = config['eval_batch']
    root = OUTPUT/arm/f's{seed}'
    destination = root/'heldout'
    destination.mkdir(exist_ok=True)
    env = ModeConditionedGrasp(MODEL,'pure',approach_weight=config['approach_weight'],coverage_weight=config['coverage_weight'])
    net, _ = runner.initialize_matched(env,0,.1)
    run = runner.evaluator(env,net)
    with np.load(HISTORY/'confirmation_01/eval/reference/step_000000000/initial_states.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['seeds'],ids)
        archived_qpos = z['qpos']
    for step in STEPS:
        weight = root/'ppo'/f'step_{step:09d}/params.pkl'
        path = destination/f'step_{step:09d}.json'
        binding = dict(weight_sha256=digest(weight), seeds=ids, plan_sha256=digest(plan_path), backend='cpu')
        if not path.is_file():
            params = pickle.loads(weight.read_bytes())
            episodes, initial = [], []
            for offset in range(0,count,batch):
                cases = ids[offset:offset+batch]
                qpos, trace = jax.device_get(run(params,jp.asarray(cases,jp.int32)))
                if not np.isfinite(qpos).all() or not all(np.isfinite(value).all() for value in trace.values()):
                    raise ValueError('Nonfinite phase BC/PPO episode')
                _, trials = runner.summarize(trace,cases)
                episodes.extend(trials)
                initial.extend(qpos.tolist())
            save(path,dict(episodes=episodes,qpos=initial,binding=binding))
        record = read(path)
        if record['binding'] != binding:
            raise ValueError(f'Replay changed at {path}')
        verify_episodes(record['episodes'],ids)
        np.testing.assert_allclose(record['qpos'],archived_qpos,atol=2e-7,rtol=0)
        save(OUTPUT/'initial_qpos.json',record['qpos'],freeze=True)
        print(arm,seed,step,sum(row['success30'] for row in record['episodes']),'/',count,flush=True)


def report():
    measures = {}
    for seed in SEEDS:
        rates, effects = {}, {}
        for arm in ARMS:
            work = OUTPUT/arm/f's{seed}'
            cases = []
            for step in STEPS:
                record = read(work/'heldout'/f'step_{step:09d}.json')
                verify_episodes(record['episodes'],record['binding']['seeds'])
                if (record['binding']['weight_sha256'] != digest(work/'ppo'/f'step_{step:09d}/params.pkl')
                        or record['qpos'] != read(OUTPUT/'initial_qpos.json')):
                    raise ValueError(f'Unbound independent result for {work}, {step}')
                cases.append({row['seed']:int(row['success30']) for row in record['episodes']})
            effects[arm] = cases
            rates[arm] = np.asarray([sum(panel.values())/len(panel) for panel in cases])
        measures[seed] = dict(curves={arm:dict(success_rate=rates[arm].tolist(),
                            **convergence(np.asarray(STEPS),rates[arm],.75)) for arm in ARMS},
            paired={step:paired(effects['recovery'][i],effects['original'][i]) for i,step in enumerate(STEPS)},
            auc_delta_after_adjusting_for_bc_start=float(
                np.trapezoid(rates['recovery']-rates['original'],STEPS)/STEPS[-1]
                -(rates['recovery'][0]-rates['original'][0])))
    save(OUTPUT/'comparison.json',dict(steps=STEPS,per_seed=measures))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('bc','ppo','replay','report','audit'),required=True)
    parser.add_argument('--arm',choices=ARMS)
    parser.add_argument('--seed',type=int,choices=SEEDS)
    args = parser.parse_args()
    if args.stage == 'audit':
        for seed in SEEDS:
            for stage in ('bc','ppo'):
                source,_,_ = recipe(seed,stage)
                print(source.name,flush=True)
        return
    if args.stage == 'report':
        report()
        return
    if args.arm is None or args.seed is None or jax.default_backend() != 'cpu':
        parser.error('Use CPU and choose a matched arm and training seed')
    if args.stage == 'replay':
        replay(args.arm,args.seed)
    else:
        train(args.arm,args.seed,args.stage)


if __name__ == '__main__':
    main()
