"""Compare the two matched F01 demonstration sets before the first PPO update."""

from argparse import ArgumentParser
from pathlib import Path

import jax
import jax.numpy as jp
from ml_collections import ConfigDict
import numpy as np

from orca_benchmark_env import OrcaBenchmark
from run_s19_f01_dataset import F01, ORIGINAL_DATA, archive_plan
from run_s19_guidance_history import digest, read, save
from s19_ppo_resume import atomically_pickle, instrument
from train_orca_comparison import fit_bc, initialize, make_evaluator


def scores(trace):
    finite = np.isfinite(trace['qpos']).all(-1) & np.isfinite(trace['qvel']).all(-1)
    valid = (trace['alive'] & finite & (trace['released'] > 0) &
             (trace['forbidden'] == 0) & (trace['thumb'] > 0) &
             (trace['contacts'] >= 2) & (trace['cube_z'] > trace['spawn_z']-.01))
    current = best = np.zeros(len(valid), dtype=int)
    for frame in valid.T:
        current = np.where(frame, current+1, 0)
        best = np.maximum(best, current)
    hold = best*.05
    np.testing.assert_allclose(hold, trace['hold'].max(axis=1), rtol=0, atol=1e-4)
    if not np.isfinite(trace['initial_qpos']).all() or valid.shape[1] != 800:
        raise ValueError('F01 evaluation had invalid initial states or horizon')
    return hold, best >= 600


def make_reset_evaluator(env, net):
    factory, _ = instrument(make_evaluator, (
        ('    keys = jax.vmap(jax.random.PRNGKey)(jp.array(seeds, dtype=jp.int32))',
         '    keys = seeds'),
        ('    def evaluate(params):', '    def evaluate(params, keys=keys):'),
        ('            return jax.lax.scan(step, (state, jp.bool_(True)), None, length=800)[1]',
         '            result = jax.lax.scan(step, (state, jp.bool_(True)), None, length=800)[1]\n'
         '            return dict(result, initial_qpos=state.data.qpos)'),
    ))
    return factory(env, net, None)


def replay(root, name, seed, dataset, net, initial, run, seeds):
    folder = root/f'{name}_seed{seed}'
    folder.mkdir(exist_ok=True)
    path = folder/'result.json'
    inputs = dict(train_seed=seed, seeds=seeds, demonstration_sha256=digest(dataset),
                  online_steps=0, bc_updates=2000, init_std=.7)
    if not path.is_file():
        params, losses = fit_bc(net, initial, dataset, 2000, seed)
        save(folder/'bc_loss.json', losses)
        atomically_pickle(folder/'params.pkl', jax.device_get(params))
        parts = []
        for index in range(0, len(seeds), 8):
            keys = jax.vmap(jax.random.PRNGKey)(jp.asarray(seeds[index:index+8], jp.int32))
            parts.append(jax.device_get(run(params, keys)))
        trace = {key: np.concatenate([block[key] for block in parts]) for key in parts[0]}
        hold, success = scores(trace)
        pending = folder/'trajectories.tmp.npz'
        np.savez_compressed(pending, **trace)
        pending.replace(folder/'trajectories.npz')
        save(path, dict(inputs, params_sha256=digest(folder/'params.pkl'), longest_hold_sec=hold.tolist(),
                        success30=success.tolist()))
    result = read(path)
    if (any(result[k] != v for k,v in inputs.items()) or
            result['params_sha256'] != digest(folder/'params.pkl')):
        raise ValueError(f'F01 BC evaluation no longer matches its scope at {folder}')
    with np.load(folder/'trajectories.npz', allow_pickle=False) as trace:
        hold, success = scores(trace)
        np.testing.assert_array_equal(success, result['success30'])
        np.testing.assert_allclose(hold, result['longest_hold_sec'], rtol=0, atol=1e-6)
        qpos = trace['initial_qpos']
    print(name, seed, int(success.sum()), len(seeds), flush=True)
    return result, qpos


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mapped-data', type=Path, required=True)
    args = parser.parse_args()
    plan = archive_plan()
    seeds = read(F01/'manifest.json')['heldout_seeds']
    env_config = F01/'bc_seed0/env_config.json'
    cfg = read(env_config)
    if any(read(Path(job['archive'])/'env_config.json') != cfg for job in plan['jobs']):
        raise ValueError('F01 jobs use multiple starting environments')
    for data in (ORIGINAL_DATA, args.mapped_data):
        with np.load(data, allow_pickle=False) as archive:
            if (archive['obs'].shape != (5,800,95) or archive['action'].shape != (5,800,17)
                    or not archive['alive'].all() or np.any(archive['hold_sec'].max(axis=1) < 30)):
                raise ValueError(f'The demonstration eligibility or data volume changed at {data}')
    args.output.mkdir(parents=True, exist_ok=True)
    name_hashes = {name: digest(Path(__file__).with_name(name)) for name in (
        'evaluate_s19_f01_bc_start.py', 'train_orca_comparison.py', 'orca_benchmark_env.py')}
    save(args.output/'protocol.json', dict(seeds=seeds, train_seeds=list(range(5)), bc_updates=2000,
                                          new_sha256=digest(args.mapped_data), old_sha256=digest(ORIGINAL_DATA),
                                          source_sha256=name_hashes, env_sha256=digest(env_config),
                                          backend=jax.default_backend()), freeze=True)
    env = OrcaBenchmark(ConfigDict(cfg))
    net, _ = initialize(env, 0, .7)
    run = make_reset_evaluator(env, net)
    comparisons = []
    resetq = None
    for seed in range(5):
        _, params = initialize(env, seed, .7)
        old, q0 = replay(args.output, 'original', seed, ORIGINAL_DATA, net, params, run, seeds)
        new, q1 = replay(args.output, 'recovery', seed, args.mapped_data, net, params, run, seeds)
        if resetq is None:
            resetq = q0
        np.testing.assert_array_equal(resetq, q0)
        np.testing.assert_array_equal(q0, q1)
        a, b = map(np.asarray, (new['success30'], old['success30']))
        comparisons.append(dict(seed=seed, recovery=int(a.sum()), original=int(b.sum()),
                                recovery_only=int((a & ~b).sum()), original_only=int((b & ~a).sum())))
        save(args.output/'progress.json', dict(training_seed_pairs=len(comparisons), comparisons=comparisons))
    delta = np.array([(row['recovery']-row['original'])/len(seeds) for row in comparisons])
    rng = np.random.default_rng(20261123)
    intervals = np.quantile(rng.choice(delta, size=(10000,len(delta)), replace=True).mean(axis=1), [.025,.975])
    save(args.output/'comparison.json', dict(comparisons=comparisons, matched_reset_qpos=True,
                                            mean_paired_delta=float(delta.mean()),
                                            seed_bootstrap_95=intervals.tolist()))


if __name__ == '__main__':
    main()
