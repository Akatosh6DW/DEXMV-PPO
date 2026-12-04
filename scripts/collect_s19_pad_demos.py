"""Replay a pad-task teacher in small CPU batches and bind the demonstrations."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from run_s19_guidance_history import digest, read, save


ARRAYS = ('obs', 'action', 'active')
BATCH = 4


def collect(args):
    import jax
    import jax.numpy as jp

    from run_s05_job import evaluator, summarize
    from orca_residual_controls import load_reference
    from s19_fixed_tasks import TASKS
    from s19_ppo_resume import instrument
    from train_orca_matched import initialize_matched

    if jax.default_backend() != 'cpu':
        raise RuntimeError('The paired demonstration collection uses the CPU runtime')
    cfg = read(args.archive)
    seeds = list(range(cfg['eval_start'], cfg['eval_start']+cfg['eval_count']))
    contract = dict(task=args.task, seeds=seeds, batch=BATCH, model_sha256=digest(args.model),
                    reference_sha256=digest(args.reference), archive_config_sha256=digest(args.archive),
                    evaluator_sha256=digest(Path(__file__)))
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output/'protocol.json', contract, freeze=True)
    settings = {key: cfg[key] for key in ('pad_shaping', 'height_weight')}
    env = TASKS[args.task](args.model, 'pure', args.reference, **settings)
    if env.physics_backend != cfg['physics_backend']:
        raise ValueError('Demonstration scene uses a different physics backend')
    net, params = initialize_matched(env, cfg['seed'], cfg['std'])
    teacher, _ = load_reference(args.reference, env._lowers, env._uppers, env._config.initial_ctrl,
                                 env.dt, 800, env._config.max_ctrl_delta)
    factory, _ = instrument(evaluator, (
        ('def evaluate(params):', 'def evaluate(params, reset_seeds):'),
        ('jp.array(seeds, jp.int32)', 'jp.array(reset_seeds, jp.int32)'),
    ))
    evaluate = factory(env, net, seeds[:BATCH], jp.asarray(teacher))
    for offset in range(0, len(seeds), BATCH):
        current = seeds[offset:offset+BATCH]
        stem = args.output/f'batch_{offset:03}'
        packet, receipt = stem.with_suffix('.npz'), stem.with_suffix('.json')
        if receipt.is_file():
            verify_batch(stem, current, contract)
            continue
        initial, trace = jax.device_get(evaluate(params, np.asarray(current, dtype=np.int32)))
        if not np.isfinite(initial).all() or not all(np.isfinite(value).all() for value in trace.values()):
            raise FloatingPointError(f'Nonfinite teacher rollout in seeds {current}')
        _, episodes = summarize(trace, current)
        flags = np.asarray([episode['success30'] for episode in episodes])
        candidate = stem.with_suffix('.tmp.npz')
        np.savez_compressed(candidate, qpos=initial, **{key: trace[key][flags] for key in ARRAYS})
        candidate.replace(packet)
        save(receipt, dict(seeds=current, episodes=episodes, data_sha256=digest(packet), protocol=contract))
        print(f'{args.task} demonstrations {current[0]}–{current[-1]} strict={sum(flags)}/{len(current)}', flush=True)


def verify_batch(stem, seeds, contract):
    receipt = read(stem.with_suffix('.json'))
    if ((receipt['seeds'], receipt['protocol'], receipt['data_sha256'])
            != (seeds, contract, digest(stem.with_suffix('.npz')))
            or [row['seed'] for row in receipt['episodes']] != seeds
            or any(type(row['success30']) is not bool for row in receipt['episodes'])):
        raise ValueError(f'Invalid demonstration batch at {stem}')
    return receipt['episodes']


def load_collection(folder):
    contract = read(folder/'protocol.json')
    batch_size = contract['batch']
    if batch_size != BATCH or contract['evaluator_sha256'] != digest(Path(__file__)):
        raise ValueError(f'Unexpected demonstration runtime at {folder}')
    all_seeds = contract['seeds']
    qpos, samples = [], {}
    for offset in range(0, len(all_seeds), batch_size):
        seeds = all_seeds[offset:offset+batch_size]
        stem = folder/f'batch_{offset:03}'
        episodes = verify_batch(stem, seeds, contract)
        qualified = [row['seed'] for row in episodes if row['success30']]
        with np.load(stem.with_suffix('.npz'), allow_pickle=False) as packet:
            initial = packet['qpos']
            arrays = {name: packet[name] for name in ARRAYS}
        count = len(qualified)
        if (len(initial) != len(seeds) or not np.isfinite(initial).all()
                or arrays['obs'].shape != (count, 800, 123)
                or arrays['action'].shape != (count, 800, 17)
                or arrays['active'].shape != (count, 800)
                or not all(np.isfinite(value).all() for value in arrays.values())):
            raise ValueError(f'Unexpected demonstration array shapes at {stem}')
        qpos.append(initial)
        samples.update({seed: {name: values[index] for name, values in arrays.items()}
                        for index, seed in enumerate(qualified)})
    return contract, np.concatenate(qpos), samples


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('S05', 'S06'), required=True)
    for field in ('archive', 'model', 'reference', 'output'):
        parser.add_argument('--'+field, type=Path, required=True)
    collect(parser.parse_args())


if __name__ == '__main__':
    main()
