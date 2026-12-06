"""Resume the retained S19 raw-cylinder R1 CPU run after replaying its last original development point."""
from argparse import ArgumentParser, Namespace
import csv
from hashlib import sha256
import json
from pathlib import Path
import pickle

import numpy as np

from run_s19_cube_matrix import ROOT, SUITE, TRAINER, execute

BASE = SUITE/'S19/cylinder_raw'
RUN = BASE/'repeats/s51001/recovery_R1'
ORIGINAL_CONFIG = '85eb3ac324e19e6c799ac5880a69e6ad18704720ce8367bc0d6196ea491cb51f'
ORIGINAL_STATE = 'ab9911060a24ca9306b71b48b77897c4cd472db7dac9cb2a9e180a9d23101543'
ORIGINAL_EPISODES = '98add5d790b56ab4d7089cdb5f533ad140bea8bb4f1f16bbfb13c95e4c95d46c'
ORIGINAL_RESETS = '4911077f76d7d820931c17f683361ff0e29a5a9aaa2b97e11bbb7c40ec0823f0'
ORIGINAL_WEIGHT = '3476bbe68d7812b8ef5f447fd27c9d4f51aa853a877ccc95c1e8365088b61dd3'
SOURCE_STEP = 163840


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def inputs():
    folder = RUN/f'step_{SOURCE_STEP:09d}'
    for path, expected in ((RUN/'run_config.json', ORIGINAL_CONFIG), (folder/'episodes.json', ORIGINAL_EPISODES),
                           (folder/'initial_states.npz', ORIGINAL_RESETS), (folder/'params.pkl', ORIGINAL_WEIGHT)):
        if digest(path) != expected:
            raise ValueError(f'Original S19 cylinder input differs at {path}')
    config = read(RUN/'run_config.json')
    recipe = config['resume_recipe']
    for key in ('model', 'reference'):
        if digest(ROOT/recipe[key]) != recipe[f'{key}_sha256']:
            raise ValueError(f'Cylinder {key} differs from the frozen S19 training configuration')
    if read(BASE/'map_R1/fit.json')['methods']['recovery']['ref_sha256'] != recipe['reference_sha256']:
        raise ValueError('R1 mapping differs')
    state_hash = digest(RUN/'ppo_state.pkl')
    return config, recipe, state_hash


def qualify(config, recipe, folder):
    import jax
    from run_orca_suite_job import RAW_REFERENCE
    from s19_fixed_tasks import fixed_env, fixed_evaluator, fixed_scores
    from s19_ppo_resume import implementation
    from train_orca_acquisition import initial_gate
    from train_orca_matched import initialize_matched

    _, ppo_hash = implementation()
    if ppo_hash != recipe['implementation_sha256'] or jax.default_backend() != 'cpu':
        raise ValueError('PPO implementation or backend differs')
    env = fixed_env(recipe['task'], Path(recipe['model']), config['arm'], Path(recipe['reference']),
                    recipe['eval_benchmark'], audit=True, shaping=recipe['shaping'], pad_shaping=recipe['pad_shaping'],
                    height_weight=recipe['height_weight'], variant=recipe['variant'], raw_reference=RAW_REFERENCE)
    if initial_gate(env, count=4) != config['initial_gate']:
        raise ValueError('Archived initial contact or dimensions differ')
    net, _ = initialize_matched(env, recipe['seed'], recipe['std'])
    seeds = config['eval_seeds']
    evaluate = fixed_evaluator(recipe['task'], env, net, seeds)
    with (folder/'params.pkl').open('rb') as source:
        initial, trace = jax.device_get(evaluate(pickle.load(source)))
    with np.load(folder/'initial_states.npz', allow_pickle=False) as original:
        np.testing.assert_array_equal(original['qpos'], initial)
        np.testing.assert_array_equal(original['seeds'], seeds)
    _, episodes = fixed_scores(recipe['task'], trace, env, seeds)
    original = read(folder/'episodes.json')
    if len(episodes) != len(seeds) or len(original) != len(seeds):
        raise ValueError('Development case count differs')
    for expected, actual in zip(original, episodes, strict=True):
        for key, value in expected.items():
            if actual[key] != value:
                raise ValueError(f'Development episode {expected["seed"]} field {key} differs')
    return dict(development_cases=len(episodes), original_episode_fields=list(original[0]),
                original_runner_sha256=config['runner_sha256'], current_runner_sha256=digest(TRAINER),
                ppo_implementation_sha256=ppo_hash, source_step=SOURCE_STEP, source_state_sha256=ORIGINAL_STATE,
                source_checkpoint_sha256=ORIGINAL_WEIGHT, source_config_sha256=ORIGINAL_CONFIG)


def run(args):
    config, recipe, state_hash = inputs()
    if args.preflight:
        if state_hash != ORIGINAL_STATE:
            raise ValueError('Preflight requires the original published optimizer state')
        print('Verified original full state, checkpoint, config, mapped reference, scene, episodes and resets')
        return
    from s19_ppo_resume import EpochStore
    if state_hash != ORIGINAL_STATE and not args.receipt.is_file():
        raise ValueError('An advanced state requires the previous parity receipt')
    proof = qualify(config, recipe, RUN/f'step_{SOURCE_STEP:09d}')
    if args.receipt.is_file() and read(args.receipt) != proof:
        raise ValueError('Previous qualification differs')
    temp = args.receipt.with_suffix('.tmp')
    temp.write_text(json.dumps(proof, indent=2)+'\n')
    temp.replace(args.receipt)
    _, step, _ = EpochStore(RUN/'ppo_state.pkl', recipe).load()
    if step < SOURCE_STEP or step > recipe['steps'] or (state_hash == ORIGINAL_STATE and step != SOURCE_STEP):
        raise ValueError(f'Unexpected restored optimizer step {step}')
    print('Verified native replay and complete optimizer state at', step, flush=True)
    execution = Namespace(output=BASE/'repeats', suite='cylinder_raw', reference=Path(recipe['reference']),
                          retry_interrupted=False)
    execute(execution, 'recovery_R1', dict(recipe,interval=recipe['checkpoint_interval']))
    from report_s19_s02 import case_scores, initial_states
    steps = list(range(0, recipe['steps'] + 1, recipe['checkpoint_interval']))
    with (RUN/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    summary = read(RUN/'summary.json')
    if (summary['status'] != 'completed' or summary['final_step'] != recipe['steps']
            or [int(row['step']) for row in rows] != steps):
        raise ValueError('Incomplete training result')
    points = {}
    seeds = config['eval_seeds']
    first = initial_states(RUN/'step_000000000/initial_states.npz', seeds)
    for row, current in zip(rows, steps, strict=True):
        folder = RUN/f'step_{current:09d}'
        scores = case_scores(folder/'episodes.json', seeds)
        np.testing.assert_array_equal(initial_states(folder/'initial_states.npz', seeds), first)
        np.testing.assert_allclose(scores.mean(), float(row['clean_success30']), atol=1e-12, rtol=0)
        points[str(current)] = dict(successes=int(scores.sum()), weight_sha256=digest(folder/'params.pkl'))
    _, final, _ = EpochStore(RUN/'ppo_state.pkl', recipe).load()
    if final != steps[-1]:
        raise ValueError('Final optimizer state differs from the budget')
    target = args.receipt.with_name(args.receipt.stem+'-completed.json')
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(train_seed=recipe['seed'], resumed_from=SOURCE_STEP, final_step=final,
                                   new_steps=final-SOURCE_STEP, development_cases_per_point=len(seeds),
                                   development_points=points, final_state_sha256=digest(RUN/'ppo_state.pkl')),
                              indent=2)+'\n')
    tmp.replace(target)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--receipt', type=Path, help='Record parity evidence, then continue the archived training')
    run(parser.parse_args())
