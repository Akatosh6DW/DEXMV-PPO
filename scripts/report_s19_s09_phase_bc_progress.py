"""Audit each completed phase-BC checkpoint before independent PPO replays finish."""

from pathlib import Path

import numpy as np

from report_s19_cube import paired
from report_s19_pose import verify_episodes
from run_s19_guidance_history import digest, read, save
from run_s19_s09_phase_bc import ARMS, DEMOS, HISTORY, OUTPUT, SEEDS, STEPS, recipe


def outcomes(rows, seeds):
    verify_episodes(rows, seeds)
    return {row['seed']:int(row['success30']) for row in rows}


def bc_arm(arm, seed, teacher):
    run = OUTPUT/arm/f's{seed}'/'bc'
    binding = run/'s19_protocol.json'
    if not binding.is_file():
        return None
    source, expected, _ = recipe(seed, 'bc')
    frozen = read(binding)
    config = read(run/'run_config.json')
    summary = read(run/'summary.json')
    data = DEMOS/'matched'/arm/'trajectories.npz'
    if (frozen['arm'] != arm or frozen['stage'] != 'bc' or frozen['seed'] != seed or frozen['parent_sha256'] is not None
            or frozen['recipe_sha256'] != digest(source/'run_config.json')
            or frozen['teacher_sha256'] != digest(data) or frozen['teacher_sha256'] != teacher['matched_dataset_sha256'][arm]
            or config['dataset_sha256'] != frozen['teacher_sha256'] or Path(config['dataset']) != data
            or config['backend'] != 'cpu' or summary['status'] != 'completed' or summary['final_step'] != 0
            or any(config[key] != expected[key] for key in ('seed', 'steps', 'bc_updates', 'eval_start', 'eval_count', 'env_config'))):
        raise ValueError(f'S09 phase-BC checkpoint differs from the matched protocol at {run}')
    seeds = list(range(config['eval_start'], config['eval_start']+config['eval_count']))
    checkpoint = run/'step_000000000'
    with np.load(checkpoint/'initial_states.npz', allow_pickle=False) as reset:
        np.testing.assert_array_equal(reset['seeds'], seeds)
        qpos = reset['qpos']
    rows = read(checkpoint/'episodes.json')
    scores = outcomes(rows, seeds)
    if sum(scores.values())/len(seeds) != summary['success30']['last']:
        raise ValueError(f'S09 phase-BC evaluation count differs from its episodes at {run}')
    return dict(cases=len(seeds), successes=sum(scores.values()), scores=scores,
                checkpoint_sha256=digest(checkpoint/'params.pkl'), summary_sha256=digest(run/'summary.json'),
                mean_hold_seconds=float(np.mean([row['hold_sec'] for row in rows])),
                forbidden=sum(row['forbidden'] for row in rows),
                max_released_penetration_m=max(row['max_released_penetration_m'] for row in rows)), qpos


def replayed_panels():
    plan = HISTORY/'confirmation_01/plan.json'
    spec = read(plan)
    seeds = list(range(spec['eval_start'], spec['eval_start']+spec['eval_count']))
    plan_hash = digest(plan)
    result = {}
    for seed in SEEDS:
        points = {}
        for step in STEPS:
            matched = {}
            for arm in ARMS:
                root = OUTPUT/arm/f's{seed}'
                path = root/'heldout'/f'step_{step:09d}.json'
                if not path.is_file():
                    continue
                policy = root/'ppo'/f'step_{step:09d}'/'params.pkl'
                expected = dict(weight_sha256=digest(policy), seeds=seeds, plan_sha256=plan_hash, backend='cpu')
                record = read(path)
                if record['binding'] != expected:
                    raise ValueError(f'Unexpected S09 phase-PPO checkpoint at {path}')
                # Replay commits the canonical starts on its first complete panel.
                reference = OUTPUT/'initial_qpos.json'
                if not reference.is_file():
                    continue
                if record['qpos'] != read(reference):
                    raise ValueError(f'S09 phase-PPO changed the independent starts at {path}')
                matched[arm] = outcomes(record['episodes'], seeds)
            if matched:
                points[step] = dict(successes={arm:sum(scores.values()) for arm,scores in matched.items()})
                if all(arm in matched for arm in ARMS):
                    points[step]['recovery_minus_original'] = paired(matched['recovery'], matched['original'])
        if points:
            result[seed] = points
    return dict(seeds=seeds, panels=result)


def main():
    teacher = read(DEMOS/'coverage.json')
    completed = {}
    for seed in SEEDS:
        arms = {arm:result for arm in ARMS if (result := bc_arm(arm, seed, teacher)) is not None}
        if not arms:
            continue
        row = dict(arms={arm:result[0] for arm,result in arms.items()})
        if all(arm in arms for arm in ARMS):
            np.testing.assert_array_equal(arms['original'][1], arms['recovery'][1])
            row['recovery_minus_original'] = paired(arms['recovery'][0]['scores'], arms['original'][0]['scores'])
        completed[seed] = row
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save(OUTPUT/'verified_progress.json', dict(bc_development=completed, ppo_independent=replayed_panels()))
    print({seed:{arm:panel['successes'] for arm,panel in row['arms'].items()} for seed,row in completed.items()}, flush=True)


if __name__ == '__main__':
    main()
