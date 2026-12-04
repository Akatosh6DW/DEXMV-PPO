"""Replay S09 residual optimizer experiments with matched original and R1 references."""

from argparse import ArgumentParser
from contextlib import ExitStack
import csv
from functools import partial
from inspect import getfile
from pathlib import Path
import subprocess
import sys
from time import time_ns
from unittest.mock import patch

import jax
import numpy as np
from brax.training.agents.ppo import losses as ppo_losses

from collect_s19_s09_reference_starts import FIT, SUITE
from report_s19_cube import convergence, paired
from report_s19_pose import audit, verify_episodes
from run_s09_bc_trust import trusted_loss, with_std
from run_s09_constrained_ppo import OptimizerProxy
from run_s09_contact_break import BreakGrasp
from run_s09_contact_margin import MarginGrasp
from run_s09_long_credit_ppo import credit_options
from run_s09_motion_reward import MotionGrasp
from run_s09_persistent_reward import PersistentGrasp
from run_s09_residual_acquisition_noise import wrap_network
from run_s09_temporal_ppo import temporal_options
from run_s09_training_jitter import training_environment
from run_s09_transition_ppo import FIELDS, transition_wrap, wrapper
from run_s19_guidance_history import digest, read, save
from s19_ppo_resume import instrument
import run_s09_job
import train_s19_pose


ROOT = SUITE.parents[1]
HISTORY = SUITE/'S09/bc_repair/ppo_improvement_20261018'
OUTPUT = SUITE/'S19/S09/residual_optimizer_history'
ARMS = ('original','recovery')
JOBS = ('E03_residual_g099','E04_residual_g0999','E10_residual_low_noise',
        'E11_residual_scaled_noise_lr','E12_residual_low_lr_only','E35_residual_low_noise_fast_critic',
        'E17_residual_transition','E20_residual_fast_critic',
        'E26_residual_best_continue','E28_residual_annealed_continue',
        'E43_residual_temporal80','E45_residual_temporal_long',
        'E52_residual_temporal_s14102','E54_residual_temporal_s14103',
        'E06_residual_persistence','E23_residual_contact_margin',
        'E37_residual_contact_break','E40_residual_contact_break_long',
        'E47_residual_valid_motion','E49_residual_valid_motion_long',
        'E21_residual_teacher','E57_residual_acquisition_exploration',
        'E61_residual_long_credit','E64_residual_training_jitter5')
REWARD_ENVIRONMENTS = {
    'S09-R2_qualified_hold_progress': (PersistentGrasp, 'hold_weight', 'hold_progress_weight'),
    'S09-R3_contact_margin': (MarginGrasp, 'contact_target', 'contact_shaping_target_n'),
    'S09-R4_contact_break': (BreakGrasp, 'break_penalty', 'contact_break_penalty'),
    'S09-R5_valid_motion': (MotionGrasp, 'motion_weight', 'motion_weight'),
}


def reward_recipe(config, setup, directory):
    version = config['reward_version']
    if version == 'S09-R0' and setup['reward_version'] == 'S09-R0 unchanged':
        return None
    if version not in REWARD_ENVIRONMENTS or setup['reward_version'] != version:
        raise ValueError(f'The archived S09 reward is unsupported at {directory}')
    model, argument, field = REWARD_ENVIRONMENTS[version]
    source_sha256 = digest(Path(getfile(model)))
    weight = setup[field]
    if source_sha256 != setup['reward_source_sha256'] or weight != config[field]:
        raise ValueError(f'The archived S09 reward formula differs at {directory}')
    return dict(version=version, parameters={argument: weight}, source_sha256=source_sha256)


def rollout_variants(path, environment):
    variants = {}
    for label, implementation in (('credit', credit_options), ('exploration', wrap_network),
                                  ('training_jitter', training_environment)):
        sidecar = path/f'{label}_config.json'
        if sidecar.is_file():
            variants[label] = read(sidecar)
            if variants[label]['source_sha256'] != digest(Path(getfile(implementation))):
                raise ValueError(f'Archived rollout variant implementation differs at {sidecar}')
    if 'credit' in variants:
        credit = variants['credit']
        credit_options(credit['gae_lambda'])
        if (credit['reward_version'], credit['discount'], credit['unroll_length'],
                credit['bootstrap_at_fragment_end'], credit['inference_changed']) != ('S09-R0 unchanged', .99, 80, True, False):
            raise ValueError(f'Archived GAE recipe differs at {path}')
    if 'exploration' in variants:
        explore = variants['exploration']
        if (not 1 <= explore['acquisition_noise_scale'] <= 10 or explore['phase_input_index'] != 93
                or explore['early_phase_upper_exclusive'] != 1 or explore['method'] != 'residual'
                or explore['acquisition_seconds'] != environment['release_sec']
                or explore['residual_bound_rad'] != environment['residual_bound']
                or not explore['deterministic_mean_unchanged'] or not explore['sampling_and_loss_same_distribution']
                or explore['deployment_uses_wrapper']):
            raise ValueError(f'Archived acquisition exploration recipe differs at {path}')
    if 'training_jitter' in variants:
        reset = variants['training_jitter']
        jitter = reset['training_jitter_m']
        if (not .002 <= jitter <= .01 or reset['evaluation_jitter_m'] != .002
                or reset['evaluation_env_config'] != environment or environment['jitter'] != .002
                or reset['training_env_config'] != dict(environment, jitter=jitter)
                or not reset['separate_native_physics_objects'] or not reset['evaluation_callback_environment_unchanged']):
            raise ValueError(f'Archived training-only jitter recipe differs at {path}')
    return variants


def source_recipe(job):
    path = HISTORY/job
    cfg = read(path/'run_config.json')
    setup = read(path/'improvement_config.json')
    if (cfg['method'] != 'residual' or cfg['orientation'] != 'uniform' or setup['conditioned']
            or set(setup['training_overrides']) != {'discounting'}):
        raise ValueError(f'Unsupported archived S09 controller: {path}')
    reward = reward_recipe(cfg['env_config'], setup, path)
    with (path/'metrics.csv').open() as file:
        steps = [int(x['step']) for x in csv.DictReader(file)]
    if (len(steps) != cfg['evals'] or steps[0] or steps[-1] != cfg['steps'] or sorted(set(steps)) != steps):
        raise ValueError(f'The historical curve is incomplete: {path}')
    critic, logged, transition, teacher = None, False, None, None
    if (path/'constraint_config.json').is_file():
        constraints = read(path/'constraint_config.json')
        if (not constraints['training_episode_logging'] or constraints['teacher_used_at_inference']
                or constraints['actor_learning_rate'] != cfg['learning_rate']
                or constraints['source_sha256'] != digest(ROOT/'scripts/run_s09_constrained_ppo.py')):
            raise ValueError(f'Unexpected PPO loss at {path}')
        critic = constraints['critic_learning_rate']
        logged = True
        if constraints['teacher_kl_weight']:
            loss_source = digest(Path(getfile(trusted_loss)))
            if (constraints['teacher_kl_weight'] < 0
                    or loss_source != digest(path/'sources/run_s09_bc_trust.py')):
                raise ValueError(f'Archived teacher KL implementation differs at {path}')
            teacher = dict(weight=constraints['teacher_kl_weight'], source_sha256=loss_source)
    if (path/'transition_config.json').is_file():
        transition = read(path/'transition_config.json')
        expected = dict(preserved_fields=list(FIELDS), reward_changed=False, physics_changed=False,
                        evaluation_changed=False, source_sha256=digest(ROOT/'scripts/run_s09_transition_ppo.py'),
                        upstream_wrapper_sha256=digest(Path(wrapper.__file__)))
        if 'environment_reward_version' in transition:
            expected['environment_reward_version'] = cfg['env_config']['reward_version']
        if transition != expected:
            raise ValueError(f'Archived training transition wrapper differs at {path}')
    temporal = None
    variants = rollout_variants(path, cfg['env_config'])
    if (path/'temporal_config.json').is_file():
        temporal = read(path/'temporal_config.json')
        length = temporal['unroll_length']
        gae_lambda = variants['credit']['gae_lambda'] if 'credit' in variants else .95
        expected = dict(temporal_options(length), control_seconds_per_sequence=cfg['env_config']['ctrl_dt']*length,
                        transitions_per_batch=2560, transitions_per_minibatch=640,
                        gradient_updates_per_batch=16, gae_lambda=gae_lambda, discount=.99,
                        source_sha256=digest(ROOT/'scripts/run_s09_temporal_ppo.py'))
        if temporal != expected or setup['training_overrides']['discounting'] != temporal['discount']:
            raise ValueError(f'Archived PPO temporal partition differs at {path}')
    if variants and (temporal is None or temporal['unroll_length'] != 80):
        raise ValueError(f'Archived rollout variant requires the 80-step control at {path}')
    old_parent = Path(cfg['checkpoint']) if cfg['checkpoint'] else None
    if old_parent and (old_parent.parent.parent.name not in JOBS or digest(old_parent) != cfg['checkpoint_sha256']):
        raise ValueError(f'Unknown parent for {path}')
    lineage = dict(job=job, historical_config_sha256=digest(path/'run_config.json'),
                   historical_metrics_sha256=digest(path/'metrics.csv'), optimizer=setup['training_overrides'],
                   source_sha256=digest(Path(__file__)), initial_std=setup.get('initial_std_override'),
                   critic_learning_rate=critic, training_episode_logging=logged, transition=transition,
                   temporal=temporal, reward=reward, rollout_variants=variants, teacher=teacher)
    return cfg, steps, lineage, old_parent


def configure_sampler(kwargs, lineage):
    if lineage['transition']:
        kwargs['wrap_env_fn'] = transition_wrap
    temporal = lineage['temporal']
    if temporal:
        if (kwargs['num_envs'], kwargs['num_minibatches'], kwargs['num_updates_per_batch']) != (32, 4, 4):
            raise ValueError('The archived S09 temporal partition requires the original PPO sampler')
        kwargs.update(temporal_options(temporal['unroll_length']), gae_lambda=temporal['gae_lambda'])
    variants = lineage['rollout_variants']
    if 'exploration' in variants:
        if kwargs['normalize_observations']:
            raise ValueError('The acquisition gate expects unnormalized observations')
        original = kwargs['network_factory']
        multiplier = variants['exploration']['acquisition_noise_scale']

        def factory(*args, **options):
            return wrap_network(original(*args, **options), multiplier)

        kwargs['network_factory'] = factory
    if 'training_jitter' in variants:
        evaluation = kwargs['environment']
        jitter = variants['training_jitter']
        training = training_environment(evaluation, jitter['training_jitter_m'])
        if training.native is evaluation.native or training._config.to_dict() != jitter['training_env_config']:
            raise ValueError('The training-only reset recipe differs from the archive')
        # The historical factory loads the bank from disk. Keep the selected R1 controls in the new environment.
        training.reference_ctrl = evaluation.reference_ctrl
        kwargs['environment'] = training


def train(job, arm):
    cfg, steps, lineage, old_parent = source_recipe(job)
    folder = OUTPUT/job/arm
    current = None
    if old_parent:
        current = OUTPUT/old_parent.parent.parent.name/arm/old_parent.parent.name/'params.pkl'
    lineage['parent_sha256'] = digest(current) if current else None
    # Set only the original experimental controls while preserving the core resume mechanics.
    def step_training(ppo,kwargs,previous,store):
        kwargs.update(lineage['optimizer'])
        if lineage['initial_std'] is not None:
            kwargs['restore_params'] = with_std(kwargs['restore_params'],lineage['initial_std'])
        configure_sampler(kwargs, lineage)
        if lineage['training_episode_logging']:
            kwargs.update(log_training_metrics=True, training_metrics_steps=10240)
        rate = lineage['critic_learning_rate']
        teacher = lineage['teacher']
        with ExitStack() as changes:
            if rate is not None:
                optimizer = OptimizerProxy(ppo.__globals__['optax'], rate)
                changes.enter_context(patch.dict(ppo.__globals__, optax=optimizer))
            if teacher:
                loss = trusted_loss(ppo_losses.compute_ppo_loss, kwargs['restore_params'], teacher['weight'])
                changes.enter_context(patch.object(ppo_losses, 'compute_ppo_loss', loss))
            return ppo(**kwargs,s19_restore=previous,s19_commit=store.save)

    if not (folder/'summary.json').is_file():
        resumable = (folder/'s19_resume.json').is_file()
        if folder.exists() and not resumable:
            folder.rename(folder.with_name(f'{arm}.interrupted.{time_ns()}'))
        entry, _ = instrument(train_s19_pose.main, (
            ("    store = EpochStore(spec.output/'ppo_state.pkl', recipe)",
             "    recipe['optimizer_history'] = lineage\n    store = EpochStore(spec.output/'ppo_state.pkl', recipe)"),
            ('return ppo(**kwargs, s19_restore=previous, s19_commit=store.save)',
             'return step_training(ppo, kwargs, previous, store)'),
        ), lineage=lineage, step_training=step_training)
        options = ['--task','S09','--method','residual','--allow-cpu','--output',str(folder),'--input',cfg['input']]
        options += ['--fit',str(FIT)] if arm == 'recovery' else ['--archived-control']
        if current:
            options += ['--checkpoint',str(current)]
        if resumable:
            options.append('--resume')
        for key in ('seed','steps','evals','eval_start','eval_count','eval_batch','std','learning_rate',
                    'approach_weight','coverage_weight','orientation'):
            options.extend(('--'+key.replace('_','-'),str(cfg[key])))
        reward = lineage['reward']
        env = run_s09_job.OrcaS09Grasp
        if reward:
            reward_env, _, _ = REWARD_ENVIRONMENTS[reward['version']]
            env = partial(reward_env, **reward['parameters'])
        with patch.object(sys,'argv',[sys.argv[0],*options]), patch.object(run_s09_job,'OrcaS09Grasp',env):
            entry()
    actual = read(folder/'run_config.json')
    if (actual['backend'] != 'cpu' or any(actual[key] != cfg[key] for key in (
            'seed','steps','evals','eval_start','eval_count','learning_rate','std','env_config','model_sha256','reference_sha256'))
            or read(folder/'s19_resume.json')['optimizer_history'] != lineage):
        raise ValueError(f'CPU run differs from the S09 optimizer history at {folder}')
    return folder


def development(folder, cfg, steps):
    seeds = list(range(cfg['eval_start'],cfg['eval_start']+cfg['eval_count']))
    result = read(folder/'summary.json')
    if result['status'] != 'completed' or [row['step'] for row in result['rows']] != steps:
        raise ValueError(f'Incomplete optimizer curve at {folder}')
    results, initial = {}, None
    for step,row in zip(steps,result['rows'],strict=True):
        path = folder/f'step_{step:09d}'
        episodes = read(path/'episodes.json')
        verify_episodes(episodes,seeds)
        result = {e['seed']:int(e['success30']) for e in episodes}
        np.testing.assert_allclose(sum(result.values())/len(seeds),row['success30'],rtol=0,atol=1e-12)
        with np.load(path/'initial_states.npz',allow_pickle=False) as case:
            np.testing.assert_array_equal(case['seeds'],seeds)
            qpos = case['qpos']
        if initial is not None:
            np.testing.assert_array_equal(qpos,initial)
        initial = qpos
        results[step] = result
    rates = np.asarray([np.mean(list(point.values())) for point in results.values()])
    return results,initial,convergence(np.asarray(steps),rates,.75)


def trial(job, evaluate):
    cfg, steps, _, _ = source_recipe(job)
    runs, curves, trials = {}, {}, {}
    initial = None
    for arm in ARMS:
        runs[arm] = train(job,arm)
        trials[arm],qpos,curves[arm] = development(runs[arm],cfg,steps)
        if initial is not None:
            np.testing.assert_array_equal(initial,qpos)
        initial = qpos
    old,archived_qpos,original_curve = development(HISTORY/job,cfg,steps)
    np.testing.assert_allclose(archived_qpos,initial,rtol=0,atol=2e-7)
    save(OUTPUT/job/'development.json',dict(steps=steps,archived_gpu=original_curve, cpu=curves,
        cpu_paired={step:paired(trials['recovery'][step],trials['original'][step]) for step in steps}))
    if evaluate:
        output = OUTPUT/job/'heldout'
        subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_s19_pose.py'),
                        '--task','S09','--output',str(output),'--verify-archived-resets','--strata','uniform',
                        '--steps',*map(str,steps),'--run',str(runs['recovery']),str(runs['original'])],check=True)
        report = audit(output,'S09',['recovery','original'],['uniform'],steps)
        save(OUTPUT/job/'independent.json',report)


def audit_history(jobs):
    records, initial_by_panel = {}, {}
    for job in jobs:
        cfg, steps, recipe, parent = source_recipe(job)
        scores, qpos, curve = development(HISTORY/job, cfg, steps)
        panel = (cfg['eval_start'], cfg['eval_count'])
        np.testing.assert_array_equal(qpos, initial_by_panel.setdefault(panel, qpos))
        records[job] = dict(steps=steps, curve=curve, train_seed=cfg['seed'], cases_per_point=cfg['eval_count'],
                            successes={step:sum(point.values()) for step, point in scores.items()},
                            recipe=recipe, parent=str(parent) if parent else None)
        partition = temporal_options(recipe['temporal']['unroll_length']) if recipe['temporal'] else {}
        print(job, records[job]['successes'], recipe['optimizer'], recipe['critic_learning_rate'], partition, flush=True)
    if tuple(jobs) == JOBS:
        save(OUTPUT/'archived_curves.json', dict(jobs=records, case_sets_share_qpos=len(initial_by_panel)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--job',choices=JOBS,nargs='+',default=JOBS)
    parser.add_argument('--audit',action='store_true')
    parser.add_argument('--list-jobs',action='store_true')
    parser.add_argument('--development-only',action='store_true')
    args = parser.parse_args()
    if args.list_jobs:
        print(*args.job, sep='\n')
        return
    if args.audit:
        audit_history(args.job)
        return
    if jax.default_backend() != 'cpu':
        parser.error('Use the common CPU reproduction interpreter')
    for job in args.job:
        trial(job,not args.development_only)


if __name__ == '__main__':
    main()
