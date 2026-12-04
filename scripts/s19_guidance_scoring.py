"""Score historical Orca test cases with the native 30-second hold rule."""

from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import pickle

import numpy as np

from run_s19_guidance_history import digest, read, save, SOURCE


TRACE_FIELDS = ('initial_qpos', 'alive', 'hold', 'thumb', 'contacts', 'forbidden',
                'released', 'cube_z', 'spawn_z')


def check_trace(trace, episodes):
    valid = ((trace['thumb'] > 0) & (trace['contacts'] >= 2) & (trace['forbidden'] == 0)
             & (trace['released'] > 0) & (trace['cube_z'] > trace['spawn_z']-.01)
             & trace['alive'])
    ticks = best = np.zeros(valid.shape[0], int)
    for current in valid.T:
        ticks = np.where(current, ticks+1, 0)
        best = np.maximum(ticks, best)
    holds = best*.05
    success = (best >= 600) & valid[:, -1]
    np.testing.assert_allclose(holds, trace['hold'].max(axis=1), rtol=0, atol=1e-5)
    np.testing.assert_allclose(holds, episodes['hold_sec'], rtol=0, atol=1e-5)
    np.testing.assert_array_equal(success, episodes['success30'])
    if not np.isfinite(trace['initial_qpos']).all() or valid.shape != (len(episodes['seeds']), 800):
        raise ValueError('Unexpected 36 mm cube trace dimensions or reset state')
    return success


def main():
    from orca_guidance_recheck import RewardAblationGrasp, make_evaluator, score
    from train_orca_residual import initialize_zero_mean
    import jax
    import jax.numpy as jp

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--suite', required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    experiment = read(args.experiment)
    suite = experiment['suites'][args.suite]
    if digest(args.reference) != experiment['reference_sha256']:
        raise ValueError('Held-out runs refer to a different fit')
    net, _ = initialize_zero_mean(0, .7)

    @lru_cache(maxsize=1)
    def evaluator(arm, jitter):
        env = RewardAblationGrasp(arm if arm != 'recovery' else 'residual', 'shaped',
                                   args.reference if arm == 'recovery' else SOURCE)
        env._config.spawn_config.cube_jitter = [jitter, jitter, 0.]
        return env, make_evaluator(env, net, None, include_initial=True)

    for name, panel in suite['test_panels'].items():
        dest = args.output/name
        dest.mkdir(exist_ok=True)
        save(dest/'protocol.json', dict(panel, paired_experiment_sha256=digest(args.experiment),
                                         evaluator_sha256=digest(Path(__file__))), freeze=True)
        results = {}
        resets = None
        seeds = panel['seeds']
        for job in suite['jobs']:
            for label, step in panel['points'].items():
                folder = dest/f"{job['name']}_{label}"
                folder.mkdir(exist_ok=True)
                weights = args.output/job['name']/f'step_{step:09d}'/'params.pkl'
                check = dict(seeds=seeds, ppo_steps=step, params_sha256=digest(weights))
                path = folder/'result.json'
                if path.exists():
                    episode = read(path)
                    if any(episode[key] != value for key, value in check.items()):
                        raise ValueError(f'Held-out result scope changed at {folder}')
                else:
                    params = pickle.loads(weights.read_bytes())
                    rows = []
                    compact = []
                    arm = 'pure' if job['arm'] == 'bc' else job['arm']
                    env, run = evaluator(arm, panel['jitter'])
                    for index in range(0, len(seeds), 8):
                        # Same deterministic controller, native physics, and seed order as the archive.
                        keys = jax.vmap(jax.random.PRNGKey)(jp.asarray(seeds[index:index+8], jp.int32))
                        trace = jax.device_get(run(params, keys))
                        if not all(np.isfinite(value).all() for value in trace.values()):
                            raise FloatingPointError(f'Nonfinite held-out trace at {folder}')
                        _, hold, success = score(trace, env)
                        rows.extend(zip(hold.tolist(), success.tolist()))
                        compact.append({key: trace[key] for key in TRACE_FIELDS})
                    episode = dict(check, hold_sec=[row[0] for row in rows],
                                   success30=[row[1] for row in rows])
                    temporary = folder/'traces.tmp.npz'
                    np.savez_compressed(temporary,
                                        **{key: np.concatenate([d[key] for d in compact]) for key in TRACE_FIELDS})
                    temporary.replace(folder/'traces.npz')
                    save(path, episode)
                with np.load(folder/'traces.npz', allow_pickle=False) as trace:
                    qpos = trace['initial_qpos']
                    if resets is None:
                        resets = qpos
                    np.testing.assert_array_equal(qpos, resets)
                    success = check_trace(trace, episode)
                results[job['name'], label] = success
                print(name, job['name'], step, int(success.sum()), len(success), flush=True)
        pairs = []
        for job in suite['jobs']:
            if job['arm'] != 'recovery':
                continue
            for control in suite['jobs']:
                if (control['arm'] == 'recovery' or job['seed'] != control['seed']
                        or job['reward'] != control['reward']):
                    continue
                for label, step in panel['points'].items():
                    new, old = results[job['name'], label], results[control['name'], label]
                    pairs.append(dict(recovery=job['name'], control=control['name'], ppo_steps=step,
                                      recovery_successes=int(new.sum()), control_successes=int(old.sum()),
                                      recovery_only=int((new & ~old).sum()),
                                      control_only=int((old & ~new).sum())))
        save(dest/'comparison.json', dict(cases_per_checkpoint=len(seeds), matched_qpos=True, pairs=pairs))
        evaluator.cache_clear()
        jax.clear_caches()


if __name__ == '__main__':
    main()
