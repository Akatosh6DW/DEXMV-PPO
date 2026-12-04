"""Replay the matched S09 full-target PPO ancestry and pose specialists."""

from argparse import ArgumentParser
from contextlib import nullcontext
import csv
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import time_ns
from unittest.mock import patch

import jax
import jax.numpy as jp
import numpy as np
import optax
from brax.training.agents.ppo import losses as ppo_losses

from make_s09_checkpoint_portfolio import choose_sources
from make_s09_mode_experts import verify_copies
from report_s19_cube import paired
from report_s19_pose import verify_episodes
from run_s09_bc_conditioned import ModeConditionedGrasp
from run_s09_constrained_ppo import OptimizerProxy
import run_s09_correlated_exploration as exploration
from run_s09_disturbance_training import DisturbanceTraining
from run_s09_mode_anchor import mode_trusted_loss
from run_s09_mode_experts import ARCHITECTURE, expert_networks, network_factory as expert_factory
from run_s09_protected_experts import audit_frozen, protect_gradients
from run_s19_guidance_history import digest, read, save
from run_s19_s09_optimizer_history import development
import run_s19_s09_phase_bc as phase_bc
import run_s19_s09_temporal_noise as temporal_noise
from s19_ppo_resume import atomically_pickle, instrument
import run_s09_job
import train_s19_pose


ROOT = phase_bc.SUITE.parents[1]
HISTORY = phase_bc.HISTORY/'ppo_improvement_20261018'
OUTPUT = phase_bc.SUITE/'S19/S09/specialist_history'
PHASE_BC = {f'I{26+i}_phase_s{seed}': seed for i, seed in enumerate(phase_bc.SEEDS)}
PROTECTED = 'E83_portfolio_protected'
UNPROTECTED = 'E84_portfolio_unprotected'
PORTFOLIO_JOBS = (PROTECTED, UNPROTECTED)
FEEDBACK_BC = 'B15_feedback_recovery_experts'
FEEDBACK_PPO = 'E102_feedback_expert_ppo'
DISTURBANCE_CONTROL = 'E94_bc_disturbance_control'
DISTURBANCE_TRAINING = 'E95_bc_disturbance_training'
DISTURBANCE_JOBS = (DISTURBANCE_CONTROL, DISTURBANCE_TRAINING)
CORRELATED = 'E100_bc_correlated_exploration'
INDEPENDENT = 'E101_bc_independent_covariance_control'
COVARIANCE_JOBS = (CORRELATED, INDEPENDENT)
MULTISOURCE_CONTROLS = ('E55_bc_budget_restart_s14121', 'E46_bc_budget_continue_s14122', 'E56_bc_budget_restart_s14123')
RETENTION = 'E72_bc_stage_retention'
JOBS = DISTURBANCE_JOBS + COVARIANCE_JOBS + (
    'E19_bc_fast_critic_long', 'E24_bc_fast_critic_continue',
    'E27_bc_fast_critic_s14102', 'E30_bc_fast_critic_continue_s14112',
    'E29_bc_fast_critic_s14103', 'E32_bc_fast_critic_continue_s14113',
    'E77_bc_late_experts', 'E78_bc_late_experts_long', 'E79_bc_late_experts_s14121',
    'E80_bc_late_experts_s14123', 'E104_experts_long_s14121', 'E105_experts_long_s14123',
) + PORTFOLIO_JOBS + MULTISOURCE_CONTROLS + (RETENTION,)
FAILURE_REPLAY = 'D55_E105_failure_replay'
QUEUE_JOBS = (*JOBS, temporal_noise.STUDY, FAILURE_REPLAY)
OPTION_KEYS = ('steps', 'evals', 'eval_count', 'eval_start', 'eval_batch', 'seed', 'std',
               'learning_rate', 'orientation', 'approach_weight', 'coverage_weight', 'bc_updates')
PORTFOLIO = HISTORY/'confirmation_portfolio_20261019'
PORTFOLIO_SOURCES = (
    ('bc', 'E27_bc_fast_critic_s14102', 0),
    ('stage', 'E30_bc_fast_critic_continue_s14112', 491520),
    ('expert', 'E78_bc_late_experts_long', 655360),
)


def disturbance_recipe(job):
    if job not in DISTURBANCE_JOBS:
        return None
    folder = HISTORY/job
    record = read(folder/'disturbance_training_config.json')
    probability = .5 if job == DISTURBANCE_TRAINING else 0.
    source = ROOT/'scripts/run_s09_disturbance_training.py'
    if (record['probability'] != probability or record['speed_mps'] != .02 or record['phase_step'] != 40
            or record['directions'] != ['+x', '-x', '+z', '-z'] or record['rng_fold_in'] != 264001
            or not record['training_only'] or record['evaluation_wrapped']
            or record['source_sha256'] != digest(source)
            or read(folder/'run_config.json')['sources'][source.name] != record['source_sha256']):
        raise ValueError(f'The historical training perturbation differs at {folder}')
    return record


def exploration_parameters(checkpoint, strength):
    params = pickle.loads(checkpoint.read_bytes())
    kernel = params[1]['params']['hidden_2']['kernel']
    matrix = exploration.head_correlation(kernel, strength)
    return dict(correlation_strength=strength, correlation_matrix=matrix.tolist(),
                independent_zero_head_columns=np.flatnonzero(np.linalg.norm(np.asarray(kernel, dtype=float)[:, :17], axis=0)
                                                             <= 1e-10).tolist(),
                eigenvalues=np.linalg.eigvalsh(matrix).tolist(), source_checkpoint_sha256=digest(checkpoint),
                source_sha256=digest(Path(exploration.__file__)))


def exploration_recipe(job, config, checkpoint):
    if job not in COVARIANCE_JOBS:
        return None
    folder = HISTORY/job
    record = read(folder/'correlated_exploration_config.json')
    settings = exploration_parameters(checkpoint, .5 if job == CORRELATED else 0.)
    scalar_keys = ('correlation_strength', 'independent_zero_head_columns', 'source_checkpoint_sha256', 'source_sha256')
    required_flags = ('correlation_fixed_during_training', 'independently_resampled_every_step',
                      'initial_marginal_std_unchanged', 'sampling_and_loss_same_distribution',
                      'mean_network_and_critic_unchanged')
    if (any(record[key] != settings[key] for key in scalar_keys) or not all(record[key] for key in required_flags)
            or Path(record['source_checkpoint']) != checkpoint or record['deterministic_deployment_needs_wrapper']
            or record['reward'] != 'S09-R0 unchanged'
            or config['sources'][Path(exploration.__file__).name] != settings['source_sha256']):
        raise ValueError(f'The historical exploration recipe differs at {folder}')
    np.testing.assert_allclose(record['correlation_matrix'], settings['correlation_matrix'], atol=1e-14, rtol=0)
    np.testing.assert_allclose(record['eigenvalues'], settings['eigenvalues'], atol=1e-13, rtol=0)
    return settings['correlation_strength']


def protected_modes(selection):
    modes = selection['selected_source_by_mode']
    if len(modes) != 6 or set(modes).difference(('bc', 'stage', 'expert')):
        raise ValueError('The portfolio must select one source for each of the six modes')
    return [mode for mode, source in enumerate(modes) if source != 'expert']


def retention_recipe(job):
    if job != RETENTION:
        return None
    folder = HISTORY/job
    record = read(folder/'mode_anchor_config.json')
    script = ROOT/'scripts/run_s09_mode_anchor.py'
    if (record['anchor_modes'] != [0, 3, 5] or record['anchor_weight'] != .1
            or record['teacher'] != 'restored stage-start actor' or record['gate'] != 'raw initial mode onehot columns 95:101'
            or record['reduction'] != 'mean across all rollout samples, unselected samples contribute zero'
            or record['teacher_used_at_inference'] or record['reference_action_added']
            or record['reward_version'] != 'S09-R0 unchanged' or record['source_sha256'] != digest(script)
            or read(folder/'run_config.json')['sources'][script.name] != record['source_sha256']):
        raise ValueError('The frozen S09 retention loss differs from the original recipe')
    return record


class ProtectedOptimizer(OptimizerProxy):
    def __init__(self, original, critic_rate, frozen):
        super().__init__(original, critic_rate)
        self.frozen = frozen

    def adam(self, learning_rate):
        optimizer = super().adam(learning_rate)
        return optax.chain(protect_gradients(self.frozen), optimizer) if self.frozen else optimizer


def recipe(job):
    folder = HISTORY/job
    cfg = read(folder/'run_config.json')
    setup = read(folder/'improvement_config.json')
    loss = read(folder/'constraint_config.json')
    routed = (folder/'mode_expert_config.json').is_file()
    if (cfg['method'] != 'guided' or cfg['dataset'] is not None or cfg['orientation'] != 'uniform'
            or cfg['env_config']['observation_variant'] != 'initial_pose_mode_onehot_95_101'
            or not setup['conditioned'] or setup['initial_std_override'] is not None
            or setup['reward_version'] != 'S09-R0 unchanged' or setup['training_overrides'] != {'discounting': .99}
            or setup['source_sha256'] != digest(ROOT/'scripts/run_s09_ppo_improvement.py')
            or loss['actor_learning_rate'] != cfg['learning_rate'] or loss['critic_learning_rate'] != .0003
            or loss['teacher_kl_weight'] or not loss['training_episode_logging']
            or loss['source_sha256'] != digest(ROOT/'scripts/run_s09_constrained_ppo.py')):
        raise ValueError(f'Unexpected historical expert-ancestry recipe at {folder}')
    parent = Path(cfg['checkpoint'])
    if digest(parent) != cfg['checkpoint_sha256']:
        raise ValueError(f'Archived PPO parent changed at {folder}')
    if routed:
        rule = read(folder/'mode_expert_config.json')
        if (cfg['policy_architecture'] != ARCHITECTURE or rule['policy_architecture'] != ARCHITECTURE
                or rule['routing'] != 'argmax(raw_state[95:101])' or rule['expert_count'] != 6
                or rule['reference_joint_targets_used'] or rule['shared_actor_parameters']
                or cfg['sources']['run_s09_mode_experts.py'] != digest(ROOT/'scripts/run_s09_mode_experts.py')):
            raise ValueError(f'Archived expert routing differs at {folder}')
    ancestor = parent
    if job == FEEDBACK_PPO:
        if not routed or parent != HISTORY/FEEDBACK_BC/'step_000000000/params.pkl':
            raise ValueError('The original expert PPO should continue from the feedback BC specialists')
    elif job in PORTFOLIO_JOBS:
        selection_file = PORTFOLIO/'selection.json'
        selection = read(selection_file)
        if (not routed or parent != PORTFOLIO/'candidate/params.pkl'
                or selection['candidate_sha256'] != digest(parent)):
            raise ValueError(f'Archived portfolio fine-tuning has a different starting policy at {folder}')
        if job == PROTECTED:
            protection = read(folder/'protection_config.json')
            if (protection['protected_modes'] != protected_modes(selection)
                    or protection['selection_sha256'] != digest(selection_file)
                    or protection['source_checkpoint_sha256'] != digest(parent)
                    or protection['source_sha256'] != digest(ROOT/'scripts/run_s09_protected_experts.py')
                    or not all(protection[key] for key in ('new_adam_moments', 'reward_unchanged',
                                'observation_unchanged', 'all_orientation_training'))):
                raise ValueError(f'Archived schedule for frozen actors differs at {folder}')
    elif routed:
        conversion = read(parent.with_name('conversion.json'))
        ancestor = Path(conversion['source_checkpoint'])
        if (conversion['derived_checkpoint_sha256'] != digest(parent)
                or conversion['source_checkpoint_sha256'] != digest(ancestor)
                or conversion['source_sha256'] != digest(ROOT/'scripts/make_s09_mode_experts.py')):
            raise ValueError(f'Archived expert expansion differs at {folder}')
    dependency = ancestor.parent.parent.name
    if job not in (*PORTFOLIO_JOBS, FEEDBACK_PPO) and dependency not in PHASE_BC and dependency not in JOBS[:JOBS.index(job)]:
        raise ValueError(f'Unexpected expert ancestor for {job}: {ancestor}')
    with (folder/'metrics.csv').open() as stream:
        steps = [int(row['step']) for row in csv.DictReader(stream)]
    if sorted(set(steps)) != steps or len(steps) != cfg['evals'] or steps[0] != 0 or steps[-1] != cfg['steps']:
        raise ValueError(f'Incomplete archived ancestry curve at {folder}')
    return cfg, steps, ancestor, routed, loss['critic_learning_rate']


def rebuilt_parent(ancestor, arm, routed):
    name = ancestor.parent.parent.name
    if name in PHASE_BC:
        source = phase_bc.OUTPUT/arm/f's{PHASE_BC[name]}'/'bc'/ancestor.parent.name/'params.pkl'
        binding = read(source.parent.parent/'s19_protocol.json')
        if binding['arm'] != arm or binding['stage'] != 'bc' or binding['seed'] != PHASE_BC[name]:
            raise ValueError(f'The demonstration lineage differs at {source}')
    else:
        source = OUTPUT/arm/name/ancestor.parent.name/'params.pkl'
    if not routed:
        return source
    folder = OUTPUT/arm/'expert_inputs'/name
    output = folder/'params.pkl'
    if not output.is_file():
        folder.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder.parent) as temporary:
            candidate = Path(temporary)/'candidate'
            subprocess.run([sys.executable, ROOT/'scripts/make_s09_mode_experts.py',
                            '--source', source, '--output', candidate], cwd=ROOT, check=True)
            candidate.replace(folder)
    conversion = read(folder/'conversion.json')
    if (conversion['source_checkpoint_sha256'] != digest(source)
            or conversion['derived_checkpoint_sha256'] != digest(output)):
        raise ValueError(f'The rebuilt specialist parent is detached from its source at {folder}')
    return output


def train(job, arm):
    cfg, steps, ancestor, routed, critic_rate = recipe(job)
    disturbance = disturbance_recipe(job)
    strength = exploration_recipe(job, cfg, ancestor)
    retention = retention_recipe(job)
    frozen = []
    selection_hash = None
    if job in PORTFOLIO_JOBS:
        build_portfolio(arm)
        parent = OUTPUT/arm/'portfolio/params.pkl'
        selection_file = parent.with_name('selection.json')
        selection_hash = digest(selection_file)
        if job == PROTECTED:
            frozen = protected_modes(read(selection_file))
    else:
        if job == FEEDBACK_PPO:
            source = OUTPUT.parent/'feedback_teacher'/arm/FEEDBACK_BC
            parent = source/'step_000000000/params.pkl'
            feedback = read(source/'data_binding.json')
            if feedback['arm'] != arm or feedback['phase_only']:
                raise ValueError(f'The expert PPO parent does not come from the registered feedback BC at {source}')
            selection_hash = digest(source/'data_binding.json')
        else:
            parent = rebuilt_parent(ancestor, arm, routed)
    output = OUTPUT/arm/job
    covariance = exploration_parameters(parent, strength) if strength is not None else None
    record = dict(historical_config_sha256=digest(HISTORY/job/'run_config.json'),
                  phase_arm=arm, parent_sha256=digest(parent), routed=routed, source_sha256=digest(Path(__file__)),
                  protected_modes=frozen, selection_sha256=selection_hash, training_disturbance=disturbance,
                  exploration_covariance=covariance, retention=retention)

    def update(ppo, kwargs, previous, store):
        kwargs.update(discounting=.99, log_training_metrics=True, training_metrics_steps=10240)
        if disturbance:
            kwargs['environment'] = DisturbanceTraining(kwargs['environment'], disturbance['probability'],
                                                         disturbance['speed_mps'])
        if covariance is not None:
            factory = kwargs['network_factory']
            matrix = covariance['correlation_matrix']
            kwargs['network_factory'] = lambda *args, **options: exploration.wrap_network(factory(*args, **options), matrix)
        optimizer = ProtectedOptimizer(ppo.__globals__['optax'], critic_rate, frozen)
        loss = nullcontext()
        if retention:
            if kwargs['normalize_observations']:
                raise ValueError('S09 retention requires the raw orientation one-hot')
            wrapped_loss = mode_trusted_loss(ppo_losses.compute_ppo_loss, kwargs['restore_params'],
                                             retention['anchor_weight'], retention['anchor_modes'])
            loss = patch.object(ppo_losses, 'compute_ppo_loss', wrapped_loss)
        with patch.dict(ppo.__globals__, optax=optimizer), loss:
            return ppo(**kwargs, s19_restore=previous, s19_commit=store.save)

    if not (output/'summary.json').is_file():
        entry, _ = instrument(train_s19_pose.main, (
            ("    store = EpochStore(spec.output/'ppo_state.pkl', recipe)",
             "    recipe['specialist_history'] = record\n    store = EpochStore(spec.output/'ppo_state.pkl', recipe)"),
            ('return ppo(**kwargs, s19_restore=previous, s19_commit=store.save)',
             'return update(ppo, kwargs, previous, store)'),
        ), record=record, update=update)
        options = ['--task', 'S09', '--archived-control', '--method', 'guided', '--allow-cpu',
                   '--output', str(output), '--input', cfg['input'], '--checkpoint', str(parent)]
        for key in OPTION_KEYS:
            options.extend(('--'+key.replace('_', '-'), str(cfg[key])))
        if (output/'s19_resume.json').is_file():
            options.append('--resume')
        elif output.exists():
            output.rename(output.with_name(f'{output.name}.interrupted.{time_ns()}'))
        with (patch.object(sys, 'argv', [sys.argv[0], *options]),
              patch.object(run_s09_job, 'OrcaS09Grasp', ModeConditionedGrasp),
              expert_networks() if routed else nullcontext()):
            entry()
    actual = read(output/'run_config.json')
    if (actual['backend'] != 'cpu' or actual['checkpoint_sha256'] != record['parent_sha256']
            or read(output/'s19_resume.json')['specialist_history'] != record
            or any(actual[key] != cfg[key] for key in (*OPTION_KEYS, 'env_config', 'model_sha256', 'reference_sha256'))):
        raise ValueError(f'New training differs from the archived specialist recipe at {output}')
    if routed:
        save(output/'run_config.json', dict(actual, policy_architecture=ARCHITECTURE))
    if job in PORTFOLIO_JOBS:
        before = output/'step_000000000/params.pkl'
        after = output/f'step_{steps[-1]:09d}/params.pkl'
        changes = audit_frozen(pickle.loads(before.read_bytes()), pickle.loads(after.read_bytes()), frozen)
        save(output/'protection_audit.json', dict(experts=changes, initial_checkpoint_sha256=digest(before),
                                                 final_checkpoint_sha256=digest(after), selection_sha256=selection_hash))
    scores, initial, curve = development(output, cfg, steps)
    old_scores, old_initial, old_curve = development(HISTORY/job, cfg, steps)
    np.testing.assert_allclose(initial, old_initial, atol=2e-7, rtol=0)
    save(output/'verified_development.json', dict(steps=steps, seeds=list(scores[0]),
         rerun=curve, archive=old_curve, per_step={n:dict(rerun=sum(scores[n].values()),
         archive=sum(old_scores[n].values())) for n in steps}))
    siblings = [OUTPUT/name/job for name in phase_bc.ARMS]
    if all((sibling/'verified_development.json').is_file() for sibling in siblings):
        original, recovery = [development(sibling, cfg, steps) for sibling in siblings]
        np.testing.assert_array_equal(original[1], recovery[1])
        (OUTPUT/'paired').mkdir(exist_ok=True)
        save(OUTPUT/'paired'/f'{job}.json', dict(steps=steps, original=original[2], recovery=recovery[2],
             recovery_minus_original={step:paired(recovery[0][step], original[0][step]) for step in steps}))
    if job in PORTFOLIO_JOBS:
        paired_development(arm, PORTFOLIO_JOBS, cfg, steps, 'protection_comparison',
                           ('protected', 'unprotected'), frozen_modes=protected_modes(read(selection_file)))
    if job in DISTURBANCE_JOBS:
        paired_development(arm, (DISTURBANCE_TRAINING, DISTURBANCE_CONTROL), cfg, steps,
                           'disturbance_comparison', ('training_disturbance', 'control'))
    if job in COVARIANCE_JOBS:
        paired_development(arm, COVARIANCE_JOBS, cfg, steps, 'covariance_comparison', ('correlated', 'independent'))
    print(arm, job, curve, flush=True)


def paired_development(arm, jobs, cfg, steps, filename, labels, **metadata):
    variants = [OUTPUT/arm/name for name in jobs]
    if not all((variant/'verified_development.json').is_file() for variant in variants):
        return
    left, right = [development(variant, cfg, steps) for variant in variants]
    np.testing.assert_array_equal(left[1], right[1])
    starts = {digest(variant/'step_000000000/params.pkl') for variant in variants}
    if len(starts) != 1 or left[0][0] != right[0][0]:
        raise ValueError('The matched policies must share the same zero-step start')
    save(OUTPUT/arm/f'{filename}.json', dict(steps=steps, curves=dict(zip(labels, (left[2], right[2]), strict=True)),
         contrast=f'{labels[0]}_minus_{labels[1]}',
         paired={step:paired(left[0][step], right[0][step]) for step in steps}, **metadata))


def assemble(load_root, selection_sources=PORTFOLIO_SOURCES):
    names, counts, params, sources = [], [], [], []
    initial, modes = None, None
    seeds = list(range(130000, 130064))
    for name, job, step in selection_sources:
        folder = load_root/job/f'step_{step:09d}'
        checkpoint = folder/'params.pkl'
        episodes = read(folder/'episodes.json')
        verify_episodes(episodes, seeds)
        with np.load(folder/'initial_states.npz', allow_pickle=False) as reset:
            np.testing.assert_array_equal(reset['seeds'], seeds)
            qpos = reset['qpos']
        group = [row['selected_reference'] for row in episodes]
        if initial is not None:
            np.testing.assert_array_equal(qpos, initial)
            np.testing.assert_array_equal(group, modes)
        initial, modes = qpos, group
        if set(group) != set(range(6)):
            raise ValueError('The portfolio development population lacks one of the six pose modes')
        names.append(name)
        counts.append([sum(row['success30'] for row in episodes if row['selected_reference'] == mode)
                       for mode in range(6)])
        params.append(pickle.loads(checkpoint.read_bytes()))
        sources.append(dict(name=name, checkpoint=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=digest(checkpoint),
                            episodes_sha256=digest(folder/'episodes.json')))
    selected = choose_sources(counts)
    actors = tuple(params[index][1]['experts'][mode] if index == 2 else params[index][1]
                   for mode, index in enumerate(selected))
    combined = (params[2][0], {'experts': actors}, params[2][2])
    return combined, dict(sources=sources, development_seeds=seeds, source_success_counts=counts,
                          selected_source_by_mode=[names[index] for index in selected],
                          predicted_development_successes=sum(counts[index][mode] for mode,index in enumerate(selected)))


def verify_portfolio():
    weights, selection = assemble(HISTORY)
    saved = read(PORTFOLIO/'selection.json')
    candidate = PORTFOLIO/'candidate/params.pkl'
    actual = pickle.loads(candidate.read_bytes())
    if (saved['candidate_sha256'] != digest(candidate)
            or any(selection[key] != saved[key] for key in ('sources', 'source_success_counts',
                    'selected_source_by_mode', 'predicted_development_successes'))):
        raise ValueError('The historical portfolio does not reproduce its selection audit')
    expected_leaves, expected_tree = jax.tree_util.tree_flatten(weights)
    actual_leaves, actual_tree = jax.tree_util.tree_flatten(actual)
    if actual_tree != expected_tree:
        raise ValueError('Historical portfolio changed the parameter tree')
    for saved_leaf, expected_leaf in zip(actual_leaves, expected_leaves, strict=True):
        np.testing.assert_array_equal(saved_leaf, expected_leaf)
    return dict(selection, candidate_sha256=digest(candidate))


def build_portfolio(arm):
    output = OUTPUT/arm/'portfolio'
    output.mkdir(parents=True, exist_ok=True)
    weights, selection = assemble(OUTPUT/arm)
    checkpoint = output/'params.pkl'
    if not checkpoint.is_file():
        atomically_pickle(checkpoint, jax.device_get(weights))
    else:
        existing = pickle.loads(checkpoint.read_bytes())
        for saved, expected in zip(jax.tree_util.tree_leaves(existing), jax.tree_util.tree_leaves(weights), strict=True):
            np.testing.assert_array_equal(saved, expected)
    reference = read(OUTPUT/arm/PORTFOLIO_SOURCES[-1][1]/'run_config.json')
    save(output/'run_config.json', dict(reference, policy_selection='per-pose historical-checkpoint selection on 64 development states',
                                       extra_training_steps=0))
    save(output/'selection.json', dict(selection, candidate_sha256=digest(checkpoint)), freeze=True)
    print(arm, 'portfolio', selection['selected_source_by_mode'], selection['predicted_development_successes'], '/ 64 predicted', flush=True)


def test_population():
    plan = read(PORTFOLIO/'plan.json')
    if ((plan['eval_start'], plan['eval_count']) != (180000, 256)
            or digest(PORTFOLIO/'selection.json') != plan['selection_sha256']
            or digest(ROOT/plan['input']/'model.xml') != plan['model_sha256']
            or digest(ROOT/plan['input']/'reference.npz') != plan['reference_sha256']):
        raise ValueError('The original portfolio test population changed')
    seeds = list(range(plan['eval_start'], plan['eval_start']+plan['eval_count']))
    counts, initial = {}, None
    for job in plan['jobs']:
        directory = ROOT/job['output']/'step_000000000'
        if digest(directory/'params.pkl') != job['checkpoint_sha256']:
            raise ValueError(f'Archived portfolio evaluation weights differ at {directory}')
        episodes = read(directory/'episodes.json')
        verify_episodes(episodes, seeds)
        counts[job['name']] = sum(row['success30'] for row in episodes)
        with np.load(directory/'initial_states.npz', allow_pickle=False) as resets:
            np.testing.assert_array_equal(resets['seeds'], seeds)
            if initial is not None:
                np.testing.assert_array_equal(resets['qpos'], initial)
            initial = resets['qpos']
    return plan, seeds, initial, counts


def evaluate_portfolio(arm):
    root = OUTPUT/arm
    plan, seeds, historical_initial, _ = test_population()
    config = read(root/'portfolio/run_config.json')
    if any(plan[key] != config[key] for key in ('model_sha256', 'reference_sha256', 'env_config')):
        raise ValueError('The rebuilt portfolio has changed the evaluation task')
    environment = ModeConditionedGrasp(ROOT/plan['input']/'model.xml', 'pure',
                                        approach_weight=config['approach_weight'], coverage_weight=config['coverage_weight'])
    selection = read(root/'portfolio/selection.json')
    cases = dict(bc=root/PORTFOLIO_SOURCES[0][1]/'step_000000000/params.pkl',
                 expert=root/PORTFOLIO_SOURCES[2][1]/'step_000655360/params.pkl',
                 portfolio=root/'portfolio/params.pkl',
                 protected=root/PROTECTED/'step_000040960/params.pkl',
                 unprotected=root/UNPROTECTED/'step_000040960/params.pkl')
    if digest(cases['portfolio']) != selection['candidate_sha256'] or set(selection['development_seeds']) & set(seeds):
        raise ValueError('The portfolio weight or the development/test split changed')
    scores = {}
    resets = OUTPUT/'heldout_initial'
    resets.mkdir(exist_ok=True)
    for name, checkpoint in cases.items():
        factory = run_s09_job.network_factory if name == 'bc' else expert_factory
        network = factory(dict(state=(123,), privileged_state=(140,)), 17)
        evaluate = run_s09_job.evaluator(environment, network)
        params = pickle.loads(checkpoint.read_bytes())
        directory = root/'heldout'/name
        directory.mkdir(parents=True, exist_ok=True)
        scores[name] = {}
        for offset in range(0, len(seeds), 8):
            batch = seeds[offset:offset+8]
            path = directory/f'batch_{batch[0]}.json'
            binding = dict(checkpoint_sha256=digest(checkpoint), seeds=batch, backend='cpu',
                           plan_sha256=digest(PORTFOLIO/'plan.json'), evaluator_sha256=digest(Path(__file__)))
            if not path.is_file():
                initial, traces = jax.device_get(evaluate(params, jp.asarray(batch, dtype=jp.int32)))
                if not all(np.isfinite(value).all() for value in traces.values()):
                    raise ValueError(f'Nonfinite portfolio episode at {path}')
                _, episodes = run_s09_job.summarize(traces, batch)
                save(path, dict(binding=binding, initial=initial.tolist(), episodes=episodes))
            data = read(path)
            if data['binding'] != binding:
                raise ValueError(f'Portfolio evaluation evidence differs at {path}')
            np.testing.assert_allclose(data['initial'], historical_initial[offset:offset+8], atol=2e-7, rtol=0)
            save(resets/f'batch_{batch[0]}.json', data['initial'], freeze=True)
            verify_episodes(data['episodes'], batch)
            scores[name].update({row['seed']:int(row['success30']) for row in data['episodes']})
        print(arm, name, 'held out', sum(scores[name].values()), '/', len(seeds), flush=True)
    save(root/'heldout/complete.json', dict(seeds=seeds, scores=scores,
         within_arm={name:paired(scores['portfolio'], scores[name]) for name in ('bc', 'expert', 'protected', 'unprotected')},
         protected_minus_unprotected=paired(scores['protected'], scores['unprotected'])))
    if all((OUTPUT/label/'heldout/complete.json').is_file() for label in phase_bc.ARMS):
        left, right = [read(OUTPUT/label/'heldout/complete.json')['scores'] for label in phase_bc.ARMS]
        save(OUTPUT/'portfolio_paired.json', dict(seeds=seeds,
             recovery_minus_original={name:paired(right[name], left[name]) for name in cases}))


def audit():
    audited = {}
    for job in (*JOBS, FEEDBACK_PPO):
        cfg, steps, ancestor, routed, _ = recipe(job)
        scores, _, curve = development(HISTORY/job, cfg, steps)
        if routed and job not in (*PORTFOLIO_JOBS, FEEDBACK_PPO):
            before = pickle.loads(ancestor.read_bytes())
            after = pickle.loads(Path(cfg['checkpoint']).read_bytes())
            verify_copies(before, after)
        audited[job] = dict(steps=steps, seeds=list(scores[0]), curve=curve, routed=routed,
                            ancestor=str(ancestor.relative_to(ROOT)), ancestor_sha256=digest(ancestor),
                            successes={step:sum(row.values()) for step, row in scores.items()},
                            training_disturbance=disturbance_recipe(job),
                            correlation_strength=exploration_recipe(job, cfg, ancestor), retention=retention_recipe(job))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save(OUTPUT/'archive.json', audited)
    _, seeds, _, counts = test_population()
    portfolio = verify_portfolio()
    frozen = protected_modes(portfolio)
    before = HISTORY/PROTECTED/'step_000000000/params.pkl'
    after = HISTORY/PROTECTED/'step_000040960/params.pkl'
    old_audit = read(HISTORY/PROTECTED/'protection_audit.json')
    changes = audit_frozen(pickle.loads(before.read_bytes()), pickle.loads(after.read_bytes()), frozen)
    if (changes != old_audit['experts'] or digest(before) != old_audit['initial_checkpoint_sha256']
            or digest(after) != old_audit['final_checkpoint_sha256']
            or digest(before) != digest(HISTORY/UNPROTECTED/'step_000000000/params.pkl')):
        raise ValueError('Historical protected and unprotected policies do not share the audited start')
    save(OUTPUT/'archive_portfolio.json', dict(portfolio, historical_test_cases=len(seeds),
         historical_test_successes=counts, historical_protected_modes=frozen, historical_actor_changes=changes))
    print('Historical specialist ancestry', len(audited), 'recipes',
          sum(len(row['seeds'])*len(row['steps']) for row in audited.values()), 'episodes', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--job', choices=(*QUEUE_JOBS, FEEDBACK_PPO))
    parser.add_argument('--arm', choices=phase_bc.ARMS)
    parser.add_argument('--portfolio', action='store_true')
    parser.add_argument('--test-portfolio', action='store_true')
    parser.add_argument('--list-jobs', action='store_true')
    args = parser.parse_args()
    if args.list_jobs:
        print(*QUEUE_JOBS, sep='\n')
    elif args.audit:
        audit()
    elif args.portfolio and args.arm:
        build_portfolio(args.arm)
    elif args.test_portfolio and args.arm and jax.default_backend() == 'cpu':
        evaluate_portfolio(args.arm)
    elif args.job == temporal_noise.STUDY and args.arm:
        subprocess.run([sys.executable, temporal_noise.__file__, '--arm', args.arm], cwd=ROOT, check=True)
    elif args.job == FAILURE_REPLAY and args.arm:
        entry = ROOT/'scripts/run_s19_s09_failure_replay.py'
        subprocess.run([sys.executable, entry, '--arm', args.arm], cwd=ROOT, check=True)
    elif args.job and args.arm and jax.default_backend() == 'cpu':
        train(args.job, args.arm)
    else:
        parser.error('Supply a job and an arm on the common CPU backend')


if __name__ == '__main__':
    main()
