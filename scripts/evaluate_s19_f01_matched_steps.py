"""Evaluate F01 policies at the same online budgets and independent initial states."""

from argparse import ArgumentParser
from pathlib import Path
import pickle

import jax
import jax.numpy as jp
from ml_collections import ConfigDict
import numpy as np

from evaluate_s19_f01_bc_start import make_reset_evaluator, scores
from orca_benchmark_env import OrcaBenchmark
from report_s19_cube import paired
from run_s19_f01_dataset import F01
from run_s19_guidance_history import digest, read, save
from train_orca_comparison import initialize


def evaluate(root, arm, checkpoint, seeds, rollout, *, cached_only=False):
    folder = root/arm/checkpoint.name
    folder.mkdir(parents=True, exist_ok=True)
    result = folder/'episodes.json'
    metadata = dict(seeds=seeds, checkpoint_sha256=digest(checkpoint/'params.pkl'))
    if not result.is_file():
        if cached_only:
            raise ValueError(f'Missing frozen F01 source panel at {folder}')
        params = pickle.loads((checkpoint/'params.pkl').read_bytes())
        parts = []
        for index in range(0,len(seeds),8):
            keys = jax.vmap(jax.random.PRNGKey)(jp.asarray(seeds[index:index+8], jp.int32))
            parts.append(jax.device_get(rollout(params, keys)))
        trace = {key:np.concatenate([block[key] for block in parts]) for key in parts[0]}
        hold, success = scores(trace)
        staged = folder/'traces.tmp.npz'
        fields = ('alive','qpos','qvel','released','forbidden','thumb','contacts','cube_z',
                  'spawn_z','hold','initial_qpos')
        np.savez_compressed(staged, **{key:trace[key] for key in fields})
        staged.replace(folder/'traces.npz')
        save(result, dict(metadata, hold_sec=hold.tolist(), success30=success.tolist()))
    record = read(result)
    if any(record[key] != value for key,value in metadata.items()):
        raise ValueError(f'F01 early panel no longer binds the trained checkpoint at {folder}')
    with np.load(folder/'traces.npz', allow_pickle=False) as trace:
        hold, success = scores(trace)
        np.testing.assert_allclose(hold, record['hold_sec'], rtol=0, atol=1e-6)
        np.testing.assert_array_equal(success, record['success30'])
        qpos = trace['initial_qpos']
    return dict(zip(seeds,success.tolist(),strict=True)), qpos


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--matrix', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--train-seed', type=int, choices=range(5), default=0)
    parser.add_argument('--include-scratch', action='store_true')
    parser.add_argument('--reuse-two-arm', type=Path)
    parser.add_argument('--steps', type=int, nargs='+',
                        default=[0,81920,163840,491520,573440,1310720])
    args = parser.parse_args()
    if sorted(set(args.steps)) != args.steps:
        parser.error('Choose unique increasing F01 checkpoints')
    if args.reuse_two_arm is not None and args.reuse_two_arm.resolve() == args.output.resolve():
        parser.error('Choose a separate output for a comparison that reuses panels')
    archive = read(F01/'manifest.json')
    seeds = archive['heldout_seeds']
    protocol = read(args.matrix/'protocol.json')
    env_path = F01/f'bc_seed{args.train_seed}'/'env_config.json'
    config = read(env_path)
    arms = [('original','bc','original_dataset_sha256'), ('recovery','mapped_bc','mapped_dataset_sha256')]
    if args.include_scratch:
        arms.append(('scratch','scratch',None))
    paths = {}
    for arm, prefix, key in arms:
        run = args.matrix/f'{prefix}_seed{args.train_seed}'
        recipe = 'scratch' if arm == 'scratch' else 'bc'
        archive_config = read(F01/f'{recipe}_seed{args.train_seed}'/'run_config.json')
        native = read(run/'run_config.json')
        frozen = ('seed','arm','steps','evals','eval_start','eval_count','learning_rate','init_std',
                  'bc_steps','demo_weight','confirmatory','model_sha256')
        if (read(run/'env_config.json') != config or any(native[field] != archive_config[field] for field in frozen)
                or (key is not None and native['dataset_sha256'] != protocol[key])
                or read(run/'immutable_recipe.json')['backend'] != protocol['backend']):
            raise ValueError(f'Unmatched F01 baseline at {run}')
        if any(not (run/f'step_{step:09d}'/'params.pkl').is_file() for step in args.steps):
            raise ValueError(f'Missing scheduled checkpoint at {run}')
        paths[arm] = run
    args.output.mkdir(parents=True, exist_ok=True)
    binding = dict(train_seed=args.train_seed, seeds=seeds, steps=args.steps,
                   training_backend=protocol['backend'], replay_backend=jax.default_backend(),
                   matrix_sha256=digest(args.matrix/'protocol.json'), env_sha256=digest(env_path))
    comparison_source = {}
    if args.reuse_two_arm is not None:
        source_protocol = args.reuse_two_arm/'protocol.json'
        source_binding = read(source_protocol)
        if any(source_binding[k] != value for k, value in binding.items()):
            raise ValueError('Cached F01 panels were run under a different protocol')
        source_report = args.reuse_two_arm/'comparison.json'
        if not read(source_report)['complete']:
            raise ValueError('Cached F01 comparison is incomplete')
        comparison_source = dict(source_protocol_sha256=digest(source_protocol),
                                 source_report_sha256=digest(source_report))
    save(args.output/'protocol.json', dict(binding, arms=list(paths), **comparison_source,
                                           evaluator_sha256=digest(Path(__file__))), freeze=True)
    env = OrcaBenchmark(ConfigDict(config))
    net, _ = initialize(env,args.train_seed,.7)
    rollout = make_reset_evaluator(env,net)
    data = {}
    anchor = None
    for step in args.steps:
        panels = {}
        for arm, run in paths.items():
            reuse = args.reuse_two_arm is not None and arm in ('original', 'recovery')
            root = args.reuse_two_arm if reuse else args.output
            panels[arm], qpos = evaluate(root, arm, run/f'step_{step:09d}', seeds, rollout, cached_only=reuse)
            if anchor is None:
                anchor = qpos
            np.testing.assert_array_equal(anchor, qpos)
        data[step] = dict(original=sum(panels['original'].values()), recovery=sum(panels['recovery'].values()),
                          paired=paired(panels['recovery'],panels['original']))
        if args.include_scratch:
            data[step].update(scratch=sum(panels['scratch'].values()),
                              recovery_vs_scratch=paired(panels['recovery'], panels['scratch']))
        save(args.output/'comparison.json', dict(cases=len(seeds), points=data, paired_qpos=True,
                                                    scheduled_steps=args.steps, complete=len(data)==len(args.steps)))
        print(step, data[step], flush=True)


if __name__ == '__main__':
    main()
