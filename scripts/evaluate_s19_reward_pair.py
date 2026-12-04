"""Replay a matched C01 reward pair in one shared evaluation graph."""

from argparse import ArgumentParser
from pathlib import Path
import pickle

import jax
import jax.numpy as jp
import numpy as np

from orca_guidance_recheck import RewardAblationGrasp, make_evaluator, score
from run_s19_guidance_history import digest, read, save
from s19_guidance_scoring import check_trace
from train_orca_residual import initialize_zero_mean


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    protocol = read(args.root/'experiment.json')
    if jax.default_backend() != protocol['backend']:
        raise ValueError('Use the original C01 training backend')
    jax.config.update('jax_default_matmul_precision', 'highest')
    jobs = {job['reward']: job for job in protocol['suites']['C01']['jobs']
            if job['seed'] == args.seed and job['arm'] == 'recovery'}
    common = ('seed', 'arm', 'init_std', 'learning_rate', 'steps', 'eval_start', 'eval_count')
    shaped, reduced = (jobs[name] for name in ('shaped', 'hold_only'))
    if any(shaped[key] != reduced[key] for key in common):
        raise ValueError('The reward pair changes more than the reward')
    runs = {reward: args.root/'C01'/job['name'] for reward, job in jobs.items()}
    configs = {reward: read(folder/'run_config.json') for reward, folder in runs.items()}
    reference = args.root/'fit/recovery_reference.npz'
    if digest(reference) != protocol['reference_sha256']:
        raise ValueError('The shared C01 mapping differs from the frozen reference')
    for reward, cfg in configs.items():
        if (cfg['reward'] != reward or cfg['arm'] != 'residual' or cfg['stochastic']
                or cfg['backend'] != protocol['backend'] or cfg['reference_sha256'] != digest(reference)
                or any(cfg[key] != jobs[reward][key] for key in common if key != 'arm')):
            raise ValueError(f'Unexpected C01 configuration at {runs[reward]}')
    if digest(runs['shaped']/'step_000000000/params.pkl') != digest(runs['hold_only']/'step_000000000/params.pkl'):
        raise ValueError('The two reward arms lack the same zero-step weights')

    seeds = list(range(shaped['eval_start'],shaped['eval_start']+shaped['eval_count']))
    if args.batch_size < 1 or len(seeds) % args.batch_size:
        parser.error('Batch size must divide the frozen test population')
    env = RewardAblationGrasp('residual', 'shaped', reference)
    net, _ = initialize_zero_mean(0,shaped['init_std'])
    evaluate = make_evaluator(env,net,None,include_initial=True)
    batches = [(seeds[offset:offset+args.batch_size],slice(offset,offset+args.batch_size))
               for offset in range(0,len(seeds),args.batch_size)]
    results = {}
    for step in (0,shaped['steps']):
        points = {}
        for reward, run in runs.items():
            directory = run/f'step_{step:09d}'
            weight = directory/'params.pkl'
            params = pickle.loads(weight.read_bytes())
            episodes = dict(seeds=seeds, hold_sec=[], success30=[])
            dev = read(directory/'episodes.json')
            with np.load(directory/'trajectories.npz',allow_pickle=False) as stored:
                expected_initial = stored['initial_qpos']
            for batch, where in batches:
                keys = jax.vmap(jax.random.PRNGKey)(jp.asarray(batch,jp.int32))
                trace = jax.device_get(evaluate(params,keys))
                _, hold, success = score(trace,env)
                np.testing.assert_array_equal(trace['initial_qpos'],expected_initial[where])
                check_trace(trace,dict(seeds=batch,hold_sec=hold.tolist(),success30=success.tolist()))
                episodes['hold_sec'].extend(hold.tolist())
                episodes['success30'].extend(success.tolist())
                print(step,reward,batch[0],int(success.sum()),'/',len(batch),flush=True)
            points[reward] = dict(episodes, weight_sha256=digest(weight), development_success=sum(dev['success30']),
                                  shared_evaluator_success=sum(episodes['success30']))
        results[step] = points
    save(args.output,dict(seed=args.seed, backend=jax.default_backend(), evaluation_reward='shaped',
         batch=args.batch_size, experiment_sha256=digest(args.root/'experiment.json'), results=results))


if __name__ == '__main__':
    main()
