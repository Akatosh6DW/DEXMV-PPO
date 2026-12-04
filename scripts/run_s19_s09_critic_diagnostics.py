"""Repeat S09's value calibration and gradient diagnostics on both E86 starts."""

from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

import diagnose_s09_critic_gradient_conflict as monte_carlo
import diagnose_s09_gae_gradient_conflict as gae
import diagnose_s09_learned_critic as calibration
import run_s09_learned_residual_experts as experts
from run_s19_guidance_history import digest, read, save
from run_s19_s09_feedback_teacher import run_stage
from run_s19_s09_specialist_history import HISTORY, OUTPUT as SPECIALISTS
from s19_ppo_resume import instrument


OUTPUT = SPECIALISTS.parent/'learned_residual_history'
COLLECT = 'D34_learned_base_critic_calibration'
MC = 'D40_critic_gradient_conflict'
GAE = 'D41_gae_gradient_conflict'
STAGES = (COLLECT, MC, GAE)
TRAINING_JOB = 'E86_learned_residual_experts'
ARMS = ('original', 'recovery')
DATA = 'critic_calibration.npz'


def registered_source(run):
    frozen = HISTORY/TRAINING_JOB
    archived = read(frozen/'run_config.json')
    config = read(run/'run_config.json')
    base_name = Path(calibration.learned.__file__).name
    source = frozen/'sources'/base_name
    expert_source = Path(experts.__file__)
    info = read(run/'learned_base_config.json')
    if (digest(source) != archived['sources'][base_name]
            or digest(expert_source) != archived['sources'][expert_source.name]
            or config['sources'][expert_source.name] != archived['sources'][expert_source.name]
            or any(config[key] != archived[key] for key in
                   ('method', 'model_sha256', 'seed', 'std', 'orientation', 'policy_architecture', 'env_config'))
            or config['checkpoint'] is not None or info['residual_bound_rad'] != .08):
        raise ValueError(f'Unexpected E86 architecture for the critic diagnosis at {run}')
    if run != frozen:
        record = read(run/'s19_residual_history.json')
        if (record['arm'] != run.parent.name or record['job'] != TRAINING_JOB
                or record['base_sha256'] != info['base_sha256']
                or record['settings']['archived_base_source_sha256'] != digest(source)):
            raise ValueError(f'The reconstructed E86 source has changed at {run}')
    return source


def diagnostic(stage, run, output, collection):
    source = registered_source(run)
    spec = spec_from_file_location('s09_diagnostic_frozen_base', source)
    assert spec is not None and spec.loader is not None
    learned = module_from_spec(spec)
    exec(compile(source.read_text(), str(source), 'exec'), learned.__dict__)
    module = {COLLECT: calibration, MC: monte_carlo, GAE: gae}[stage]
    seams = []
    if stage in (COLLECT, GAE):
        source_assertion = '        assert digest(Path(__file__).parent/name) == cfg["sources"][name]'
        start = ('    for name in ("run_s09_learned_base_residual.py", "run_s09_learned_residual_experts.py"):\n'
                 if stage == COLLECT else
                 '    for name in ("run_s09_learned_base_residual.py","run_s09_learned_residual_experts.py"):\n')
        seams.append((start+source_assertion, '    assert registered_source(run_path) == frozen_source'))
    if stage == COLLECT:
        seams.append(('    allowed = learned.runner.ROOT/"artifacts/orca_benchmark_suite/S09/bc_repair/ppo_improvement_20261018"',
                      '    allowed = output_parent'))
    entry, _ = instrument(module.main, seams, learned=learned, registered_source=registered_source,
                          run_path=run, frozen_source=source, output_parent=output.parent)
    options = ['--run', str(run), '--episodes', '32'] if stage == COLLECT else ['--diagnostic', str(collection)]
    with (patch.object(experts, 'SINGLE_FACTORY', learned.residual_factory),
          patch.object(sys, 'argv', [sys.argv[0], *options, '--output', str(output)])):
        entry()


def verify(root, run, reference):
    calibration_path = root/COLLECT
    rollout = read(calibration_path/'summary.json')
    protocol = read(calibration_path/'protocol.json')
    checkpoint = digest(run/'step_000000000/params.pkl')
    base = read(run/'learned_base_config.json')
    cfg = read(run/'run_config.json')
    data = digest(calibration_path/DATA)
    keys = ('seeds', 'discount', 'stochastic_policy', 'residual_std', 'residual_bound_rad', 'failures_retained')
    if (any(rollout[key] != protocol[key] or rollout[key] != reference[key] for key in keys)
            or rollout['status'] != 'completed' or rollout['policy_updates'] or rollout['critic_updates']
            or Path(rollout['source_run']) != run or rollout['checkpoint_sha256'] != checkpoint
            or rollout['data_sha256'] != data or rollout['model_sha256'] != cfg['model_sha256']
            or rollout['base_sha256'] != base['base_sha256']
            or rollout['base_sha256'] != digest(Path(base['base_checkpoint']))
            or rollout['source_sha256'] != digest(Path(calibration.__file__))):
        raise ValueError(f'The critic calibration does not match the frozen E86 experiment at {root}')
    with np.load(calibration_path/DATA, allow_pickle=False) as trace:
        np.testing.assert_array_equal(trace['seeds'], reference['seeds'])
        reset = trace['initial_qpos']
        active = trace['active']
        if (not np.isfinite(reset).all() or active.shape != (32, 800)
                or not active[:, 0].all() or (active[:, 1:] & ~active[:, :-1]).any()
                or int(active.sum()) != rollout['actual_environment_interactions']):
            raise ValueError(f'Invalid frozen-policy activity at {root}')
    targets = {}
    for stage, module in ((MC, monte_carlo), (GAE, gae)):
        where = root/stage
        entry = read(where/'summary.json')
        if (entry['status'] != 'completed_diagnostic_only' or entry['extra_environment_interactions']
                or entry['policy_updates'] or entry['critic_updates'] or entry['checkpoint_sha256'] != checkpoint
                or entry['data_sha256'] != data or entry['source_sha256'] != digest(Path(module.__file__))
                or entry['gradients_sha256'] != digest(where/'gradients.npz')):
            raise ValueError(f'The gradient calculation does not belong to the registered rollouts at {where}')
        targets[stage] = entry
    item = targets[GAE]
    if ((item['gamma'], item['gae_lambda'], item['unroll_length'], item['value_loss_coefficient']) != (.99, .95, 20, .5)
            or item['usable_frames_per_episode'] != 780 or item['active_frames'] != int(active[:, :780].sum())
            or item['omitted_active_frames'] != int(active[:, 780:].sum())
            or item['brax_loss_source_sha256'] != digest(Path(gae.losses.__file__))):
        raise ValueError(f'Incorrect Bellman targets or segment mask at {root}')
    return reset, dict(checkpoint_sha256=checkpoint, base_sha256=rollout['base_sha256'], data_sha256=data,
                       episodes=len(reset), active_frames=rollout['actual_environment_interactions'],
                       calibration=rollout['rows'], same_frame_target_comparison=item['comparison'])


def historical_check():
    protocol = read(HISTORY/COLLECT/'protocol.json')
    if protocol['seeds'] != list(range(240000, 240032)) or protocol['discount'] != .99:
        raise ValueError('Original D34 diagnostic seeds or discount changed')
    run = HISTORY/TRAINING_JOB
    registered_source(run)
    return (*verify(HISTORY, run, protocol), protocol)


def workflow(arm):
    archived_reset, archived, protocol = historical_check()
    root = OUTPUT/arm
    run = root/TRAINING_JOB
    if not (run/'verified_development.json').is_file():
        raise ValueError(f'Expected the committed E86 development comparison at {run}')
    for stage in STAGES:
        run_stage(root/stage, Path(__file__).resolve(), '--arm', arm, '--stage', stage)
    reset, observed = verify(root, run, protocol)
    np.testing.assert_allclose(reset, archived_reset, atol=2e-7, rtol=0)
    save(root/'critic_diagnostics.json', dict(arm=arm, observed=observed, historical=archived,
         initial_qpos_max_delta=float(np.max(np.abs(reset-archived_reset)))))
    if all((OUTPUT/name/'critic_diagnostics.json').is_file() for name in ARMS):
        for name in ARMS:
            with np.load(OUTPUT/name/COLLECT/DATA, allow_pickle=False) as data:
                np.testing.assert_array_equal(reset, data['initial_qpos'])
        save(OUTPUT/'critic_diagnostics_comparison.json', dict(seeds=protocol['seeds'], matched_initial_qpos=True,
             arms={name: read(OUTPUT/name/'critic_diagnostics.json')['observed'] for name in ARMS}))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--stage', choices=STAGES)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    if args.audit:
        _, archive, protocol = historical_check()
        save(OUTPUT/'archived_critic_diagnostics.json', dict(archive, seeds=protocol['seeds']))
        print('Historical D34/D40/D41', archive['episodes'], archive['active_frames'], flush=True)
    elif args.arm and args.stage and args.output:
        root = OUTPUT/args.arm
        diagnostic(args.stage, root/TRAINING_JOB, args.output.resolve(), root/COLLECT)
    elif args.arm and not args.stage:
        workflow(args.arm)
    else:
        parser.error('Supply a matched E86 arm or audit the archive')


if __name__ == '__main__':
    main()
