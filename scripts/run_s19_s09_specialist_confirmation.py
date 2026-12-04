"""Replay the fixed S09 PPO, retention, expert and checkpoint-portfolio panels."""

from argparse import ArgumentParser
from pathlib import Path
import pickle
import subprocess
import sys

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from analyze_s09_recovery_experts import equal_tree
from audit_s09_wide_actor import matched_actor
from evaluate_s09_failure_quality import add_reasons
from evaluate_s09_quality import quality_episodes
from freeze_s09_ppo_confirmation import require_zero_residual
from probe_s09_feedback_perturbation import native_audit
from report_orca_suite import bootstrap_interval
from report_s19_pose import verify_episodes
from run_s09_bc_conditioned import ModeConditionedGrasp
from run_s09_mode_experts import network_factory as expert_factory
from run_s19_guidance_history import digest, read, save
import run_s19_s09_optimizer_history as optimizer_history
import run_s19_s09_specialist_history as history
from s19_ppo_resume import atomically_pickle
import run_s09_job as runner


ROOT, HISTORY = history.ROOT, history.HISTORY
OUT = history.OUTPUT.parent/'specialist_confirmation'
MAIN = 'confirmation_20261019'
RETENTION = 'confirmation_retention_20261019'
STUDIES = {
    MAIN: (150000, 512, 'bc_ppo'),
    RETENTION: (160000, 256, 'candidate'),
    'confirmation_experts_20261019': (170000, 256, 'expert_last'),
    'confirmation_experts_multisource_20261021': (190000, 256, 'expert_last'),
    'confirmation_portfolio_multisource_20261021': (200000, 256, 'portfolio'),
}
BC_REPORTS = {14121: 'E19_bc_fast_critic_long', 14122: 'E27_bc_fast_critic_s14102', 14123: 'E29_bc_fast_critic_s14103'}
ARMS = ('original', 'recovery')


def group(job):
    return job.get('group', job['name'])


def lineage(study, job):
    return job['training_seed'] if study == MAIN else job.get('training_source', 14122)


def registered_jobs(study, main_group):
    if study == MAIN:
        return {(seed, role) for seed in (14101, 14102, 14103)
                for role in ('bc', 'bc_ppo', 'bc_ppo_last', 'residual')} | {(0, 'reference')}
    if study == RETENTION:
        return {(14122, role) for role in ('bc', 'stage_start', 'control_last', 'control_selected', 'candidate')}
    sources = (14121, 14122, 14123) if 'multisource' in study else (14122,)
    comparison = 'portfolio' if main_group == 'portfolio' else 'single_last'
    return {(seed, role) for seed in sources for role in ('bc', 'stage', 'expert_last', comparison)}


def plan_for(study):
    start, count, main_group = STUDIES[study]
    path = HISTORY/study/'plan.json'
    plan = read(path)
    seeds = list(range(start, start+count))
    jobs = {(lineage(study, job), group(job)): job for job in plan['jobs']}
    if ((plan['eval_start'], plan['eval_count']) != (start, count)
            or len(jobs) != len(plan['jobs']) or jobs.keys() != registered_jobs(study, main_group)
            or digest(ROOT/plan['input']/'model.xml') != plan['model_sha256']
            or digest(ROOT/plan['input']/'reference.npz') != plan['reference_sha256']):
        raise ValueError(f'S09 confirmation no longer matches the registered samples at {path}')
    return plan, jobs, seeds, digest(path)


def path_budget(study, plan, job):
    if study != MAIN:
        return job.get('path_online_steps', job.get('path_interactions'))
    role = group(job)
    if role in ('bc', 'reference'):
        return 0
    selection_role = 'bc_ppo' if role == 'bc_ppo_last' else role
    selected = next(row for row in plan['selections']
                    if (row['training_seed'], row['group']) == (lineage(study, job), selection_role))
    prefix = 'terminal' if role == 'bc_ppo_last' else 'selected'
    if selected[f'{prefix}_checkpoint'] != job['checkpoint']:
        raise ValueError(f'Historical selection does not match {job["name"]}')
    return selected[f'{prefix}_model_path_online_steps']


def archived_experiment(study, job, plan, seeds, plan_hash):
    checkpoint = ROOT/job['checkpoint']
    source_hash = job['checkpoint_sha256']
    if job.get('endpoint_pending'):
        binding = read(HISTORY/study/'execution'/f"{job['name']}_binding.json")
        if (binding['plan_sha256'] != plan_hash or binding['checkpoint'] != job['checkpoint']
                or binding['source_run_config_sha256'] != digest(checkpoint.parents[1]/'run_config.json')):
            raise ValueError(f'The endpoint was rebound outside its archived job at {checkpoint}')
        source_hash = binding['checkpoint_sha256']
    output = ROOT/job['output']
    config = read(output/'run_config.json')
    step = output/'step_000000000'
    audit = read(step/'native_replay_audit.json')
    expected_mode = job.get('method', 'guided')
    saved_checkpoint = step/'params.pkl'
    if 'checkpoint_sha256' in audit:
        proof_hash = audit['checkpoint_sha256'] == digest(saved_checkpoint)
    else:
        proof_hash = expected_mode == 'residual' and study == MAIN
        if proof_hash:
            equal_tree(pickle.loads(checkpoint.read_bytes()), pickle.loads(saved_checkpoint.read_bytes()))
    if (source_hash != digest(checkpoint) or config['checkpoint_sha256'] != source_hash
            or audit['status'] != 'verified' or not proof_hash or config['method'] != expected_mode
            or config['orientation'] != 'uniform' or (config['actor_dim'], config['critic_dim']) != (123, 140)
            or audit['trace_sha256'] != digest(step/'preview_trajectories.npz')
            or (config['eval_start'], config['eval_count'], config['eval_batch'], config['steps']) != (seeds[0], len(seeds), 8, 0)
            or any(config[key] != plan[key] for key in ('model_sha256', 'reference_sha256'))
            or ('env_config' in plan and config['env_config'] != plan['env_config'])):
        raise ValueError(f'Archived policy or physics changed at {output}')
    if group(job) == 'reference':
        require_zero_residual(pickle.loads(checkpoint.read_bytes()))
    episodes = read(step/'episodes.json')
    verify_episodes(episodes, seeds)
    with np.load(step/'initial_states.npz', allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['seeds'], seeds)
        initial = archive['qpos']
    return initial, episodes, source_hash, digest(step/'episodes.json')


def score(trace, qpos, seeds, oid):
    _, labels = runner.summarize(trace, seeds)
    return add_reasons(dict(trace, diagnostic_initial_qpos=qpos), quality_episodes(trace, labels), oid)


def verify_archived_preview(job, seeds, initial, episodes, oid):
    folder = ROOT/job['output']/'step_000000000'
    with np.load(folder/'preview_trajectories.npz', allow_pickle=False) as archive:
        ids = archive['seeds'].tolist()
        trace = {key: archive[key] for key in archive.files if key not in ('seeds', 'diagnostic_initial_qpos')}
    positions = [seeds.index(seed) for seed in ids]
    restored = score(trace, initial[positions], ids, oid)
    for expected, actual in zip((episodes[index] for index in positions), restored, strict=True):
        if expected != actual:
            raise ValueError(f'Archived preview scoring changed at {folder} on seed {expected["seed"]}')
    return len(restored)


def selection_sources(source, jobs):
    lineage_runs = [('bc', BC_REPORTS[source], 0)]
    for role in ('stage', 'expert_last'):
        step = (ROOT/jobs[source, role]['checkpoint']).parent
        lineage_runs.append((role, step.parent.name, int(step.name.split('_')[1])))
    return lineage_runs


def audit():
    reports = {}
    for name in STUDIES:
        plan, jobs, seeds, plan_hash = plan_for(name)
        model = mujoco.MjModel.from_xml_path(str(ROOT/plan['input']/'model.xml'))
        oid = int(model.jnt_qposadr[model.joint('cube_freejoint').id])
        initial, results, selections = None, {}, {}
        for (source, role), job in jobs.items():
            resets, episodes, weight, scores = archived_experiment(name, job, plan, seeds, plan_hash)
            if initial is not None:
                np.testing.assert_array_equal(initial, resets)
            initial = resets
            results[job['name']] = dict(checkpoint_sha256=weight, episodes_sha256=scores,
                                       path_online_steps=path_budget(name, plan, job),
                                       success30=sum(row['success30'] for row in episodes),
                                       recomputed_previews=verify_archived_preview(job, seeds, resets, episodes, oid))
            if role == 'portfolio':
                item = plan['selections'][str(source)]
                path = ROOT/item['path']
                old = read(path)
                params, observed = history.assemble(HISTORY, selection_sources(source, jobs))
                checkpoint = ROOT/job['checkpoint']
                if (digest(path) != item['sha256'] or old['candidate_sha256'] != weight
                        or old['tie_rule'] != 'BC then stage then endpoint'
                        or any(old[key] != observed[key] for key in ('source_success_counts', 'selected_source_by_mode',
                                                                   'predicted_development_successes'))):
                    raise ValueError(f'Archived portfolio changed its development rule at {path}')
                equal_tree(params, pickle.loads(checkpoint.read_bytes()))
                selections[source] = dict(selection_sha256=digest(path), predicted=old['predicted_development_successes'])
        reports[name] = dict(archival_plan_sha256=plan_hash, seeds=seeds, training_sources=sorted({key[0] for key in jobs}),
                             archived_panels=len(results), cases=len(results)*len(seeds), results=results, selections=selections)
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT/'archive.json', reports)
    print('Historical S09 confirmations', sum(v['archived_panels'] for v in reports.values()),
          'panels', sum(v['cases'] for v in reports.values()), 'episodes', flush=True)


def checkpoint_for(study, arm, job, jobs):
    original = ROOT/job['checkpoint']
    if job.get('method') == 'residual':
        name = original.parents[1].name
        if name not in optimizer_history.JOBS:
            raise ValueError(f'Unregistered residual history at {original}')
        return optimizer_history.OUTPUT/name/arm/original.parent.name/'params.pkl'
    if group(job) != 'portfolio':
        return history.rebuilt_parent(original, arm, routed=False)
    source = lineage(study, job)
    destination = OUT/study/arm/'candidates'/f's{source}'
    path = destination/'params.pkl'
    weights, selection = history.assemble(history.OUTPUT/arm, selection_sources(source, jobs))
    destination.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        equal_tree(weights, pickle.loads(path.read_bytes()))
    else:
        atomically_pickle(path, weights)
    save(destination/'selection.json', dict(selection, candidate_sha256=digest(path), extra_policy_updates=0), freeze=True)
    return path


def evaluation_environment(plan, job, arm, checkpoint):
    inputs = ROOT/plan['input']
    config = read(ROOT/job['output']/'run_config.json')
    options = dict(approach_weight=config['approach_weight'], coverage_weight=config['coverage_weight'],
                   orientation_mode=config['orientation'])
    mapped_reference = None
    if config['method'] == 'residual':
        env = runner.OrcaS09Grasp(inputs/'model.xml', 'residual', inputs/'reference.npz', **options)
        binding = checkpoint.parents[1]/'s19_mapping.json'
        if arm == 'recovery':
            mapping = read(binding)
            fit_path = optimizer_history.FIT
            fit = read(fit_path)
            bank = fit_path.with_name('recovery_reference.npz')
            mapped_reference = digest(bank)
            if (mapping != dict(task='S09', fit=str(fit_path.resolve()), fit_sha256=digest(fit_path),
                                mode='recovery', mapped_reference_sha256=mapped_reference)
                    or mapped_reference != fit['methods']['recovery']['sha256']
                    or fit['model_sha256'] != plan['model_sha256'] or fit['source_sha256'] != plan['reference_sha256']):
                raise ValueError(f'S09 residual policy uses an unregistered R1 bank at {checkpoint}')
            with np.load(bank, allow_pickle=False) as archive:
                controls = archive['ctrl']
            if (controls.shape != env.reference_ctrl.shape or not np.isfinite(controls).all()
                    or np.any(controls < np.asarray(env._lowers)-1e-6)
                    or np.any(controls > np.asarray(env._uppers)+1e-6)):
                raise ValueError(f'Invalid mapped S09 controls at {bank}')
            env.reference_ctrl = jp.asarray(controls)
        elif binding.is_file():
            raise ValueError(f'Archived residual condition has a mapped reference at {checkpoint}')
    else:
        env = ModeConditionedGrasp(inputs/'model.xml', 'pure', **options)
    if env._config.to_dict() != config['env_config']:
        raise ValueError(f'The S09 confirmation uses different physics at {checkpoint}')
    return env, mapped_reference


def evaluate(study, arm, job_name):
    plan, jobs, seeds, plan_hash = plan_for(study)
    job = next(item for item in jobs.values() if item['name'] == job_name)
    historical, _, _, _ = archived_experiment(study, job, plan, seeds, plan_hash)
    checkpoint = checkpoint_for(study, arm, job, jobs)
    folder = OUT/study/arm/job_name
    folder.mkdir(parents=True, exist_ok=True)
    env, mapped_reference = evaluation_environment(plan, job, arm, checkpoint)
    if jax.default_backend() != 'cpu':
        raise ValueError(f'The S09 confirmation uses a different backend at {folder}')
    factory = expert_factory if job.get('actor_parameter_multiplier') == 6 else runner.network_factory
    net = factory(dict(state=(123,), privileged_state=(140,)), 17)
    params = pickle.loads(checkpoint.read_bytes())
    if group(job) == 'reference':
        require_zero_residual(params)
    evaluate_batch = runner.evaluator(env, net)
    reset = jax.jit(env.reset)
    actor = matched_actor(net.policy_network, 8)
    infer_preview = jax.jit(lambda obs: net.parametric_action_distribution.mode(
        actor.apply(params[0], params[1], {'state': obs})))
    identity = dict(arm=arm, source_checkpoint=str(checkpoint.relative_to(ROOT)), source_sha256=digest(checkpoint),
                    archived_plan_sha256=plan_hash, job=job_name, path_online_steps=path_budget(study, plan, job),
                    mapped_reference_sha256=mapped_reference,
                    backend='cpu', evaluator_sha256=digest(Path(__file__)))
    save(folder/'protocol.json', identity, freeze=True)
    rows, initial = [], []
    for start in range(0, len(seeds), 8):
        batch = seeds[start:start+8]
        path = folder/f'batch_{batch[0]}.json'
        binding = dict(identity, seeds=batch)
        if not path.is_file():
            poses, trace = jax.device_get(evaluate_batch(params, jp.asarray(batch, jp.int32)))
            if not all(np.isfinite(array).all() for array in trace.values()):
                raise FloatingPointError(f'Nonfinite expert confirmation at {path}')
            scores = score(trace, poses, batch, env.oid)
            preview = []
            if start == 0:
                predicted = np.asarray(infer_preview(jp.asarray(trace['obs'][:4])))
                for i, seed in enumerate(batch[:4]):
                    state = reset(jax.random.PRNGKey(seed))
                    one = {key: value[i] for key, value in trace.items()}
                    active = one['active'].astype(bool)
                    action_error = float(np.max(np.abs(predicted[i][active]-one['action'][active]), initial=0))
                    if action_error > 1e-5:
                        raise ValueError(f'The preview is detached from its checkpoint at seed {seed}')
                    evidence = native_audit(ROOT/plan['input']/'model.xml', state, one)
                    trace_file = folder/f'preview_{seed}.npz'
                    np.savez_compressed(trace_file, **one)
                    preview.append(dict(seed=seed, trace_sha256=digest(trace_file), action_max_error=action_error, **evidence))
            save(path, dict(binding=binding, qpos=poses.tolist(), episodes=scores, verified_preview=preview))
        evidence = read(path)
        if evidence['binding'] != binding:
            raise ValueError(f'Different R1 ancestry or case order at {path}')
        np.testing.assert_allclose(evidence['qpos'], historical[start:start+len(batch)], atol=2e-7, rtol=0)
        verify_episodes(evidence['episodes'], batch)
        if start == 0:
            preview = evidence['verified_preview']
            if [row['seed'] for row in preview] != batch[:4] or any(
                    row['trace_sha256'] != digest(folder/f"preview_{row['seed']}.npz")
                    or row['action_max_error'] > 1e-5 or row['max_qpos_error'] >= 3e-6
                    or row['max_qvel_error'] >= 1e-4 for row in preview):
                raise ValueError(f'The first four native replays are unverified at {path}')
        rows.extend(evidence['episodes'])
        initial.extend(evidence['qpos'])
        print(study, arm, job_name, len(rows), '/', len(seeds), flush=True)
    save(folder/'complete.json', dict(protocol=identity, seeds=seeds, qpos=initial, episodes=rows))


def compare(study):
    plan, jobs, seeds, plan_hash = plan_for(study)
    base = OUT/study
    base.mkdir(parents=True, exist_ok=True)
    anchor, cells = None, {}
    for arm in ARMS:
        for key, job in jobs.items():
            path = base/arm/job['name']/'complete.json'
            if not path.is_file():
                continue
            result = read(path)
            protocol = result['protocol']
            mapped = arm == 'recovery' and job.get('method') == 'residual'
            expected_bank = digest(optimizer_history.FIT.with_name('recovery_reference.npz')) if mapped else None
            if (protocol['arm'] != arm or protocol['job'] != job['name'] or result['seeds'] != seeds
                    or protocol['archived_plan_sha256'] != plan_hash
                    or protocol['path_online_steps'] != path_budget(study, plan, job)
                    or protocol['mapped_reference_sha256'] != expected_bank
                    or protocol['source_sha256'] != digest(ROOT/protocol['source_checkpoint'])):
                raise ValueError(f'Mismatched fixed expert score at {path}')
            if anchor is not None:
                np.testing.assert_array_equal(anchor, result['qpos'])
            anchor = result['qpos']
            verify_episodes(result['episodes'], seeds)
            cells.setdefault(arm, {})[key] = np.asarray([row['success30'] for row in result['episodes']], int)
    outcome = {arm: {jobs[key]['name']:int(row.sum()) for key, row in table.items()} for arm, table in cells.items()}
    effects = {}
    if all(arm in cells for arm in ARMS):
        original, recovery = (cells[arm] for arm in ARMS)
        main_group = STUDIES[study][2]
        for control in sorted({key[1] for key in jobs} - {main_group}):
            def control_key(seed):
                return (0 if control == 'reference' else seed, control)

            lines = [seed for seed in sorted({key[0] for key in jobs})
                     if all((seed, main_group) in arm and control_key(seed) in arm for arm in (original, recovery))]
            if lines:
                delta = np.stack([(recovery[seed, main_group]-recovery[control_key(seed)])-
                                  (original[seed, main_group]-original[control_key(seed)]) for seed in lines])
                effects[control] = dict(training_sources=lines, change_in_method_advantage=float(delta.mean()),
                                        crossed_bootstrap_95=bootstrap_interval(delta) if len(lines)>1 else None)
    save(base/'verified_progress.json', dict(expected_panels=2*len(jobs), verified_panels=sum(map(len, cells.values())),
         seeds=seeds, successes=outcome, method=STUDIES[study][2], paired_methods=effects))


def workflow(arm):
    audit()
    for study in STUDIES:
        plan, _, _, _ = plan_for(study)
        for job in plan['jobs']:
            folder = OUT/study/arm/job['name']
            folder.mkdir(parents=True, exist_ok=True)
            if not (folder/'complete.json').is_file():
                with folder.with_suffix('.log').open('a') as log:
                    subprocess.run([sys.executable, '-u', Path(__file__).resolve(), '--arm', arm,
                                    '--study', study, '--job', job['name']], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            compare(study)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--study', choices=STUDIES)
    parser.add_argument('--job')
    args = parser.parse_args()
    if args.audit:
        audit()
    elif args.arm and args.study and args.job:
        evaluate(args.study, args.arm, args.job)
    elif args.arm and not args.study and not args.job:
        workflow(args.arm)
    else:
        parser.error('Supply a matched expert arm or audit the archival plans')


if __name__ == '__main__':
    main()
