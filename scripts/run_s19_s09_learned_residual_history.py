"""Compare the historical residual policies on the rebuilt S09 portfolios."""

from argparse import ArgumentParser
import csv
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import sys
from time import time_ns
from unittest.mock import patch

import jax
import numpy as np

import run_s09_job as runner
import run_s09_learned_base_residual as learned
import run_s09_learned_residual_experts as routed
import run_s09_learned_residual_warmup as warmup
import run_s09_phase_critic as phase_critic
import run_s09_residual_critic_experts as critic_experts
import run_s09_residual_phase_probe as phase_probe
from run_s19_guidance_history import digest, read, save
from run_s19_s09_optimizer_history import development
from run_s19_s09_specialist_history import FEEDBACK_BC, HISTORY, ROOT, PORTFOLIO, OUTPUT as SPECIALISTS, OPTION_KEYS
from report_s19_cube import paired
from report_s19_pose import verify_episodes
from run_s19_s09_critic_diagnostics import COLLECT as CRITIC_DIAGNOSTICS, TRAINING_JOB as CRITIC_SOURCE, workflow as critic_workflow
from run_s19_s09_teacher_takeover import PORTFOLIO_TAKEOVER
from s19_ppo_resume import EpochStore, implementation, instrument


OUTPUT = SPECIALISTS.parent/'learned_residual_history'
ARMS = ('original', 'recovery')
BASE_TRIAL = 'E85_learned_base_residual'
PROBES = {'D32_residual_before_release': 'before_release', 'D33_residual_after_release': 'after_release'}
FEEDBACK_RESIDUAL = 'E103_feedback_bc_residual'
JOBS = (
    BASE_TRIAL, CRITIC_SOURCE, 'E87_learned_residual_experts_long',
    'E88_learned_residual_experts_s14125', 'E89_learned_residual_experts_slow_actor', 'E90_learned_residual_critic_warmup',
    'E96_residual_critic_experts', 'E97_residual_shared_critic_control', 'E98_residual_phase_critic',
    'E99_residual_phase_shared_control',
) + tuple(PROBES)
SPECIALIST_CONFIRMATION = 'specialist_confirmation'
QUEUE_JOBS = (BASE_TRIAL, CRITIC_SOURCE, CRITIC_DIAGNOSTICS, *JOBS[2:], PORTFOLIO_TAKEOVER, SPECIALIST_CONFIRMATION)


def recipe(job):
    source = HISTORY/job
    config = read(source/'run_config.json')
    base = read(source/'learned_base_config.json')
    supervised_base = job == FEEDBACK_RESIDUAL
    old_start = (HISTORY/FEEDBACK_BC/'step_000000000/params.pkl' if supervised_base else PORTFOLIO/'candidate/params.pkl')
    old_config = (old_start.parent.parent if supervised_base else old_start.parent)/'run_config.json'
    if (config['method'] != 'residual' or config['orientation'] != 'uniform'
            or config['dataset'] is not None or (config['checkpoint'] is not None) != (job in PROBES)
            or config['policy_architecture'] != base['policy_architecture']
            or Path(base['base_checkpoint']) != old_start or base['base_sha256'] != digest(old_start)
            or base['base_config_sha256'] != digest(old_config)
            or base['base_parameters_in_optimizer'] or base['base_is_pure_bc'] != supervised_base
            or not base['base_action_uses_current_state'] or not base['critic_initialized_from_frozen_base']
            or base['reward_version'] != 'S09-R0 unchanged'):
        raise ValueError(f'Unexpected frozen base at {source}')
    with (source/'metrics.csv').open() as stream:
        steps = [int(row['step']) for row in csv.DictReader(stream)]
    expected_count = config['evals'] if config['steps'] else 1
    if sorted(set(steps)) != steps or len(steps) != expected_count or (steps[0], steps[-1]) != (0, config['steps']):
        raise ValueError(f'The original residual curve is incomplete at {source}')
    legacy = learned
    extra = []
    preserved = {'learned_base_config': base}
    if job in PROBES:
        old_parent = HISTORY/BASE_TRIAL/'step_000040960/params.pkl'
        gate = read(source/'phase_probe.json')
        if (Path(config['checkpoint']) != old_parent or config['checkpoint_sha256'] != digest(old_parent)
                or (config['steps'], config['eval_start'], config['eval_count']) != (0, 130016, 8)
                or (gate['phase'], gate['gate_feature'], gate['boundary_step'], gate['optimizer_updates'])
                   != (PROBES[job], 112, 60, 0)):
            raise ValueError(f'Archive changed the phase diagnostic or its parent at {source}')
        legacy = phase_probe
        extra = ['--correction-phase', gate['phase']]
        preserved['phase_probe'] = gate
    if (source/'residual_expert_config.json').is_file():
        legacy = routed
        preserved['residual_expert_config'] = read(source/'residual_expert_config.json')
    for filename, wrapper, flag, key in (
        ('residual_warmup_config', warmup, '--actor-warmup-steps', 'actor_warmup_transitions'),
        ('critic_expert_config', critic_experts, '--critic-experts', 'critic_count'),
        ('phase_critic_config', phase_critic, '--critic-routing', 'routing'),
    ):
        sidecar = source/(filename+'.json')
        if sidecar.is_file():
            legacy = wrapper
            item = read(sidecar)
            if item['source_sha256'] != digest(Path(wrapper.__file__)):
                raise ValueError(f'Archived residual wrapper differs at {sidecar}')
            preserved[filename] = item
            extra.extend((flag, str(item[key])))
    for wrapper in {learned, legacy, *([routed] if 'residual_expert_config' in preserved else [])}:
        current = Path(wrapper.__file__)
        file = source/'sources'/current.name if wrapper is learned else current
        if config['sources'][file.name] != digest(file):
            raise ValueError(f'Archived residual source {file.name} differs at {source}')
    preserved['archived_base_source_sha256'] = config['sources'][Path(learned.__file__).name]
    return config, steps, legacy, extra, preserved


def evidence(folder, config, steps):
    if config['steps']:
        return development(folder, config, steps)
    checkpoint = folder/'step_000000000'
    seeds = list(range(config['eval_start'], config['eval_start']+config['eval_count']))
    episodes = read(checkpoint/'episodes.json')
    verify_episodes(episodes, seeds)
    rates = {row['seed']:int(row['success30']) for row in episodes}
    summary = read(folder/'summary.json')
    rate = sum(rates.values())/len(seeds)
    if summary['status'] != 'completed' or summary['final_step'] or summary['success30']['last'] != rate:
        raise ValueError(f'Incomplete zero-update diagnosis at {folder}')
    with np.load(checkpoint/'initial_states.npz', allow_pickle=False) as resets:
        np.testing.assert_array_equal(resets['seeds'], seeds)
        initial = resets['qpos']
    return {0: rates}, initial, dict(success=rate, checkpoints=1, training_steps=0)


def phase_comparison(arm, config):
    root = OUTPUT/arm
    if not all((root/job/'verified_development.json').is_file() for job in PROBES):
        return
    gates = {phase:evidence(root/job, config, [0]) for job,phase in PROBES.items()}
    anchor = gates['before_release'][1]
    np.testing.assert_array_equal(gates['after_release'][1], anchor)
    results = {phase:packet[0][0] for phase,packet in gates.items()}
    max_initial_delta = {}
    seeds = list(results['before_release'])
    for label, step in (('zero_correction', 0), ('all_corrections', 40960)):
        folder = root/BASE_TRIAL/f'step_{step:09d}'
        with np.load(folder/'initial_states.npz', allow_pickle=False) as resets:
            lookup = {int(seed):qpos for seed,qpos in zip(resets['seeds'], resets['qpos'], strict=True)}
            starts = np.asarray([lookup[seed] for seed in seeds])
            np.testing.assert_allclose(starts, anchor, atol=2e-7, rtol=0)
            max_initial_delta[label] = float(np.max(np.abs(starts-anchor)))
        episodes = {row['seed']:row for row in read(folder/'episodes.json')}
        selected = [episodes[seed] for seed in seeds]
        verify_episodes(selected, seeds)
        results[label] = {row['seed']:int(row['success30']) for row in selected}
    save(root/'phase_diagnostic.json', dict(seeds=seeds, scores=results, scope='post-hoc original development subset',
         max_initial_qpos_delta=max_initial_delta,
         versus_all={label:paired(scores, results['all_corrections']) for label,scores in results.items()
                     if label != 'all_corrections'}))


def train(job, arm):
    config, steps, legacy, extra, settings = recipe(job)
    output = OUTPUT/arm/job
    if job == FEEDBACK_RESIDUAL:
        source = SPECIALISTS.parent/'feedback_teacher'/arm/FEEDBACK_BC
        base = source/'step_000000000/params.pkl'
        base_config = source/'run_config.json'
        selection = source/'data_binding.json'
        if read(selection)['arm'] != arm or read(selection)['phase_only']:
            raise ValueError(f'The reconstructed feedback BC differs at {source}')
    else:
        base = SPECIALISTS/arm/'portfolio/params.pkl'
        base_config = base.with_name('run_config.json')
        selection = base.with_name('selection.json')
        if read(selection)['candidate_sha256'] != digest(base):
            raise ValueError(f'The reconstructed base changed at {base}')
    base_hash = digest(base)
    parent = OUTPUT/arm/BASE_TRIAL/'step_000040960/params.pkl' if job in PROBES else None
    record = dict(arm=arm, job=job, base_sha256=base_hash, base_config_sha256=digest(base_config),
                  parent_sha256=digest(parent) if parent else None,
                  selection_sha256=digest(selection), source_sha256=digest(Path(__file__)), settings=settings)
    store = EpochStore(output/'ppo_state.pkl', record)
    checkpoint_record = output/'s19_residual_history.json'
    if not (output/'summary.json').is_file():
        if checkpoint_record.is_file() and read(checkpoint_record) != record:
            raise ValueError(f'Cannot resume with a different frozen policy at {output}')
        if output.exists() and not checkpoint_record.is_file():
            output.rename(output.with_name(f'{output.name}.interrupted.{time_ns()}'))
        output.parent.mkdir(parents=True, exist_ok=True)
        resume = checkpoint_record.is_file()
        previous = store.load() if resume and store.path.is_file() else None
        ppo, _ = implementation()
        pristine = runner.main

        def load_records(folder):
            metrics = folder/'metrics.csv'
            if not metrics.is_file():
                return []
            with metrics.open() as stream:
                rows = [{key:int(value) if key == 'step' else float(value) if value else None
                         for key,value in row.items()} for row in csv.DictReader(stream)]
            if rows and rows[-1]['step'] > (previous[1] if previous else 0):
                raise ValueError('Saved scores are newer than the PPO state')
            return rows

        def resumable_runner():
            # Capture the environment, policy factory and evaluator after the original experiment installs them.
            entry, _ = instrument(pristine, (
                ('a.output.mkdir(parents=True, exist_ok=False)', 'a.output.mkdir(parents=True, exist_ok=resume)\n'
                 '    save(a.output/"s19_residual_history.json", record, freeze=True)'),
                ('    rows = []\n', '    rows = load_records(a.output)\n'),
                ('    def callback(step, _policy, current):\n', '    def callback(step, _policy, current):\n'
                 '        if rows and rows[-1]["step"] == int(step):\n            return\n'),
                ('folder.mkdir(exist_ok=False)', 'folder.mkdir(exist_ok=True)'),
                ('sources.mkdir()', 'sources.mkdir(exist_ok=resume)'),
                ('        with (a.output/"metrics.csv").open("w") as f:\n',
                 '        temporary = a.output/"metrics.tmp"\n        with temporary.open("w") as f:\n'),
                ('        print(json.dumps(row),flush=True)\n', '        temporary.replace(a.output/"metrics.csv")\n'
                 '        print(json.dumps(row),flush=True)\n'),
            ), resume=resume, record=record, save=save, load_records=load_records)
            entry()

        def checkpointed_ppo(**kwargs):
            # The legacy wrapper installs the exact optimizer, including warmup and routed critic state.
            with patch.dict(ppo.__globals__, optax=runner.train.optax):
                return ppo(**kwargs, s19_restore=previous, s19_commit=store.save)

        archived = HISTORY/job/'sources'/Path(learned.__file__).name
        spec = spec_from_file_location('s09_archived_learned_base', archived)
        base_module = module_from_spec(spec)
        exec(compile(archived.read_text(), str(archived), 'exec'), base_module.__dict__)
        pristine_base = base_module.main

        def learned_entry():
            # The residual-expert wrappers replace factory globals before entering the base trainer.
            entry, _ = instrument(pristine_base, (
                ('allowed = runner.ROOT/"artifacts/orca_benchmark_suite/S09/bc_repair/ppo_improvement_20261018"',
                 'allowed = destination'),
            ), destination=OUTPUT)
            entry()
        architecture = settings['learned_base_config']
        options = ['--method', 'residual', '--input', config['input'], '--allow-cpu', '--output', str(output),
                   '--frozen-base', str(base), '--residual-bound', str(architecture['residual_bound_rad']),
                   '--critic-lr', str(architecture['critic_learning_rate']), *extra]
        if parent:
            options += ['--checkpoint', str(parent)]
        for key in OPTION_KEYS:
            options.extend(('--'+key.replace('_', '-'), str(config[key])))
        with (patch.object(base_module, 'main', learned_entry), patch.object(routed, 'learned', base_module),
              patch.object(phase_probe, 'learned', base_module),
              patch.object(routed, 'SINGLE_FACTORY', base_module.residual_factory),
              patch.object(routed, 'SINGLE_INITIALIZE', base_module.initialize_residual),
              patch.object(runner, 'main', resumable_runner),
              patch.object(runner.train, 'train', checkpointed_ppo), patch.object(sys, 'argv', [sys.argv[0], *options])):
            (base_module if legacy is learned else legacy).main()
    actual = read(output/'run_config.json')
    actual_base = read(output/'learned_base_config.json')
    if (actual['backend'] != 'cpu' or read(checkpoint_record) != record or digest(base) != base_hash
            or actual_base['base_sha256'] != base_hash or actual_base['base_config_sha256'] != digest(base_config)
            or actual_base['base_is_pure_bc'] != (job == FEEDBACK_RESIDUAL)
            or (parent and actual['checkpoint_sha256'] != record['parent_sha256'])
            or any(actual[key] != config[key] for key in (*OPTION_KEYS, 'env_config', 'policy_architecture', 'model_sha256'))):
        raise ValueError(f'Rebuilt residual experiment differs from the archived recipe at {output}')
    recovered, initial, curve = evidence(output, config, steps)
    _, old_initial, _ = evidence(HISTORY/job, config, steps)
    np.testing.assert_allclose(initial, old_initial, atol=2e-7, rtol=0)
    save(output/'verified_development.json', dict(steps=steps, curve=curve,
         successes={step:sum(values.values()) for step,values in recovered.items()}))
    originals = [OUTPUT/name/job for name in ARMS]
    if all((directory/'verified_development.json').is_file() for directory in originals):
        left, right = [evidence(directory, config, steps) for directory in originals]
        np.testing.assert_array_equal(left[1], right[1])
        (OUTPUT/'paired').mkdir(exist_ok=True)
        save(OUTPUT/'paired'/f'{job}.json', dict(original=left[2], recovery=right[2],
             recovery_minus_original={step:paired(right[0][step], left[0][step]) for step in steps}))
    if job in PROBES:
        phase_comparison(arm, config)
    print(arm, job, curve, flush=True)


def audit():
    archive = {}
    for job in (*JOBS, FEEDBACK_RESIDUAL):
        config, steps, _, options, settings = recipe(job)
        scores, _, curve = evidence(HISTORY/job, config, steps)
        archive[job] = dict(steps=steps, seeds=list(scores[0]), curve=curve, options=options, settings=settings,
                            successes={step:sum(row.values()) for step,row in scores.items()})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save(OUTPUT/'archive.json', archive)
    print('Learned residual history', len(archive), 'recipes',
          sum(len(row['steps'])*len(row['seeds']) for row in archive.values()), 'episodes', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--list-jobs', action='store_true')
    parser.add_argument('--job', choices=(*QUEUE_JOBS, FEEDBACK_RESIDUAL))
    parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args()
    if args.list_jobs:
        print(*QUEUE_JOBS, sep='\n')
    elif args.audit:
        audit()
    elif args.job == PORTFOLIO_TAKEOVER and args.arm:
        entry = ROOT/'scripts/run_s19_s09_teacher_takeover.py'
        output = OUTPUT/args.arm/PORTFOLIO_TAKEOVER
        subprocess.run([sys.executable, entry, '--portfolio', '--arm', args.arm, '--output', output],
                       cwd=ROOT, check=True)
    elif args.job == SPECIALIST_CONFIRMATION and args.arm:
        entry = ROOT/'scripts/run_s19_s09_specialist_confirmation.py'
        subprocess.run([sys.executable, entry, '--arm', args.arm], cwd=ROOT, check=True)
    elif args.job and args.arm and jax.default_backend() == 'cpu':
        if args.job == CRITIC_DIAGNOSTICS:
            critic_workflow(args.arm)
        else:
            train(args.job, args.arm)
    else:
        parser.error('Specify a learned-residual job and a CPU arm')


if __name__ == '__main__':
    main()
