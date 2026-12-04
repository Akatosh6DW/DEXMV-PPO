"""Compare the two frozen S02 low-friction references on the same holdout."""

from argparse import ArgumentParser
from collections import Counter
from fcntl import LOCK_EX, flock
import pickle
from time import monotonic

import numpy as np

from report_s19_cube import episode_outcomes, paired
from report_s19_s02 import ARCHIVE, CUBE, ROOT, RUNS, case_scores, digest, initial_states, load_json
from run_s19_early_cube import wait_for_memory
from run_s19_guidance_history import save


CONDITION = 'B3_friction'
RUN = RUNS/'s1001/recovery_R1'
OUTPUT = RUNS/'friction_supervision_ablation'
FIT = CUBE/'map_R1_export/fit.json'
WEIGHTS = RUN/'step_000000000/params.pkl'
BASELINE = RUN.parent/'heldout_R1_zero_correction'
ARCHIVED_PANEL = f'eval/{CONDITION}/residual_s1001'
ARMS = ('nominal', 'recovery')
BATCH = 20


def frozen_inputs():
    archive = load_json(ARCHIVE/'protocol.json')
    spec, = (job for job in archive['jobs'] if job['name'] == ARCHIVED_PANEL)
    path = ROOT/spec['path']
    job = load_json(path)
    config = load_json(RUN/'run_config.json')
    fit = load_json(FIT)
    previous = load_json(BASELINE/'protocol.json')
    seeds = archive['test_seeds']
    checkpoint = digest(WEIGHTS)
    if (digest(path) != spec['sha256'] or job['benchmark'] != CONDITION or not job['audit']
            or seeds != list(range(job['eval_start'], job['eval_start']+job['eval_count']))
            or set(seeds) & set(config['eval_seeds'])
            or fit['task'] != 'cube' or config['method'] != 'residual'
            or fit['model_sha256'] != digest(ROOT/config['model'])
            or config['model_sha256'] != fit['model_sha256']
            or (ROOT/previous['run']).resolve() != RUN.resolve() or previous['seeds'] != seeds
            or previous['steps'] != [0] or previous['residual_gain'] != 0.
            or previous['mapping'] is not None or CONDITION not in previous['benchmark']
            or previous['checkpoint_sha256']['0'] != checkpoint):
        raise ValueError('S02 low-friction comparison does not match the frozen holdout')
    references = {}
    for arm in ARMS:
        candidate = fit['methods'][arm]['by_condition'][CONDITION]
        reference = FIT.with_name(f'candidate_{candidate}_reference.npz')
        reference_sha = digest(reference)
        if reference_sha != fit['candidates_sha256'][str(candidate)]:
            raise ValueError(f'S02 conditional reference changed at {reference}')
        references[arm] = dict(candidate=candidate, path=str(reference), sha256=reference_sha)
    if references['nominal']['sha256'] != previous['reference_sha256']:
        raise ValueError('The nominal selector no longer matches the fixed-reference baseline')
    anchor = ARCHIVE/ARCHIVED_PANEL/'step_000000000/initial_states.npz'
    baseline = BASELINE/f'{CONDITION}_step_000000000.json'
    plan = dict(seeds=seeds, batch=BATCH, benchmark=CONDITION, residual_gain=0., online_ppo_steps=0,
                fit_sha256=digest(FIT), run_config_sha256=digest(RUN/'run_config.json'),
                model_sha256=config['model_sha256'], checkpoint_sha256=checkpoint,
                archived_job_sha256=spec['sha256'], archived_initial_sha256=digest(anchor),
                baseline_episode_sha256=digest(baseline), references=references)
    return plan, config, initial_states(anchor, seeds), case_scores(baseline, seeds)


def batches(plan):
    for start in range(0, len(plan['seeds']), plan['batch']):
        yield start, plan['seeds'][start:start+plan['batch']]


def block_path(arm, seeds):
    return OUTPUT/arm/f'seed_{seeds[0]}.json'


def verify_block(path, plan_sha, arm, seeds, anchor):
    row = load_json(path)
    episodes = row['episodes']
    observed = np.asarray(row['initial_qpos'])
    if (row['protocol_sha256'] != plan_sha or row['arm'] != arm
            or [episode['seed'] for episode in episodes] != seeds or observed.shape != anchor.shape):
        raise ValueError(f'Mismatched S02 low-friction block at {path}')
    np.testing.assert_allclose(observed, anchor, atol=2e-7, rtol=0, err_msg=str(path))
    return row, episode_outcomes(episodes)


def compiled_rollout(config, reference):
    import jax
    from run_orca_suite_job import evaluator
    from s19_fixed_tasks import fixed_env, fixed_scores
    from s19_ppo_resume import instrument
    from train_orca_matched import initialize_matched

    jax.config.update('jax_pmap_shmap_merge', False)
    jax.config.update('jax_default_matmul_precision', 'highest')
    if jax.default_backend() != 'cpu':
        raise ValueError('S02 reference-only comparisons use the registered CPU replay')
    env = fixed_env('cube', ROOT/config['model'], 'residual', reference, CONDITION,
                    audit=True, shaping=config['shaping'], variant=config['variant'])
    env.residual_gain = 0.
    net, _ = initialize_matched(env, config['seed'], config['std'])
    params = pickle.loads(WEIGHTS.read_bytes())
    factory, _ = instrument(evaluator, (
        ('def evaluator(env, net, seeds):', 'def evaluator(env, net):'),
        ('    def evaluate(params):', '    def evaluate(params, seeds):'),
    ))
    evaluate = factory(env, net)

    def rollout(seeds):
        initial, trace = jax.device_get(evaluate(params, np.asarray(seeds, dtype=np.int32)))
        if np.any(trace['action']) or np.any(trace['requested_residual']):
            raise ValueError('S02 zero-gain reference requested a policy correction')
        return initial, fixed_scores('cube', trace, env, seeds)[1]

    return rollout


def run_arm(plan, config, anchor, plan_sha, arm, minimum):
    folder = OUTPUT/arm
    folder.mkdir(exist_ok=True)
    with (folder/'.lock').open('a') as lock:
        flock(lock, LOCK_EX)
        rollout = None
        for offset, seeds in batches(plan):
            path = block_path(arm, seeds)
            expected = anchor[offset:offset+len(seeds)]
            if not path.exists():
                if rollout is None:
                    wait_for_memory(minimum, 'S02 low-friction reference comparison')
                    rollout = compiled_rollout(config, plan['references'][arm]['path'])
                start = monotonic()
                initial, episodes = rollout(seeds)
                np.testing.assert_allclose(initial, expected, atol=2e-7, rtol=0)
                episode_outcomes(episodes)
                save(path, dict(arm=arm, protocol_sha256=plan_sha, initial_qpos=initial.tolist(),
                                episodes=episodes, elapsed_sec=monotonic()-start), freeze=True)
                print(arm, seeds[0], len(seeds), flush=True)
            verify_block(path, plan_sha, arm, seeds, expected)


def report(plan, anchor, baseline, plan_sha):
    counts = {arm: Counter() for arm in ARMS}
    scores = {arm: {} for arm in ARMS}
    reproduced = 0
    for offset, seeds in batches(plan):
        observed = []
        for arm in ARMS:
            path = block_path(arm, seeds)
            if not path.exists():
                continue
            row, outcomes = verify_block(path, plan_sha, arm, seeds, anchor[offset:offset+len(seeds)])
            observed.append(row['initial_qpos'])
            counts[arm].update(outcomes)
            current = (outcomes == 'success').astype(int)
            if arm == 'nominal':
                reproduced += int(np.count_nonzero(current == baseline[offset:offset+len(seeds)]))
            scores[arm].update(zip(seeds, current.tolist(), strict=True))
        if len(observed) == len(ARMS):
            np.testing.assert_array_equal(*observed)
    shared = scores['nominal'].keys() & scores['recovery'].keys()
    matched = {arm: {seed: scores[arm][seed] for seed in shared} for arm in ARMS}
    comparison = paired(matched['recovery'], matched['nominal']) if shared else None
    value = dict(complete=len(shared) == len(plan['seeds']), protocol_sha256=plan_sha, cases=len(plan['seeds']),
                 arms={arm: dict(verified=len(scores[arm]), outcomes=dict(counts[arm])) for arm in ARMS},
                 nominal_outcomes_reproduced=reproduced, recovery_vs_nominal=comparison)
    save(OUTPUT/'comparison.json', value)
    print(value, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--arm', choices=ARMS)
    mode.add_argument('--progress', action='store_true')
    parser.add_argument('--minimum-memory-kib', type=int, default=5_200_000)
    args = parser.parse_args()
    if args.minimum_memory_kib <= 0:
        parser.error('Available memory threshold must be positive')
    plan, config, anchor, baseline = frozen_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    protocol = OUTPUT/'protocol.json'
    save(protocol, plan, freeze=True)
    plan_sha = digest(protocol)
    if args.arm:
        run_arm(plan, config, anchor, plan_sha, args.arm, args.minimum_memory_kib)
    else:
        report(plan, anchor, baseline, plan_sha)


if __name__ == '__main__':
    main()
