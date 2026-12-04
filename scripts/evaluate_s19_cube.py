"""Evaluate saved S19 cube checkpoints on identical held-out Orca episodes."""

from argparse import ArgumentParser
import csv
from fcntl import LOCK_EX, flock
from hashlib import sha256
import json
from pathlib import Path
import pickle
import time

from run_orca_suite_job import MODEL, RAW_REFERENCE

import jax
import numpy as np

from orca_suite_env import BENCHMARKS
from prepare_hic_orca_object import digest
from s19_fixed_tasks import NUMERICAL_TASKS, PAD_TASKS, TASKS, disturbance_parent, fixed_env, fixed_evaluator, fixed_scores, physics_model_digest
from train_orca_matched import initialize_matched


def event(trace, index, env):
    force = np.linalg.norm(trace['push'][index], axis=1)
    times = np.flatnonzero(force > 0.)
    impulse = float(force.sum() * env.dt)
    if not len(times):
        return dict(impulse_ns=impulse, ready=False, recover_sec=None, recovered=False)
    hold = (trace['hold'][index] > 0.) & trace['alive'][index]
    start, end = times[0], times[-1]+1
    ready = bool(start >= 4 and hold[start-4:start].all())
    valid = np.flatnonzero(~hold[end:])
    recovery_tick = int(valid[-1])+1 if len(valid) else 0
    expected = env.settings['push_force'] * .2
    attained = (ready and bool(hold[-1]) and np.isclose(impulse, expected, atol=1e-7, rtol=1e-5)
                and recovery_tick * env.dt <= 1.)
    return dict(impulse_ns=impulse, ready=ready,
                recover_sec=recovery_tick*env.dt if attained else None, recovered=bool(attained))


def episode_path(directory, benchmark, step):
    return directory / f'{benchmark}_step_{step:09d}.json'


def initial_path(directory, benchmark, step):
    return directory / f'{benchmark}_step_{step:09d}_initial.npz'


def resume_rows(directory, protocol, task):
    saved = json.loads((directory/'protocol.json').read_text())
    if saved != json.loads(json.dumps(protocol)):
        raise ValueError('Resume must match the saved seeds, conditions, weights and reference')
    path = directory/'metrics.csv'
    if not path.exists():
        return {}
    result = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            key = row['benchmark'], int(row['step'])
            if key in result or key[0] not in protocol['benchmark'] or key[1] not in protocol['steps']:
                raise ValueError(f'Unexpected or duplicate evaluation row {key}')
            cases = json.loads(episode_path(directory, *key).read_text())
            metric = 'success30' if task in PAD_TASKS else 'clean_success30'
            if ([e['seed'] for e in cases] != protocol['seeds'] or int(row['count']) != len(cases)
                    or not np.isclose(float(row['clean_success30']), np.mean([e[metric] for e in cases]))):
                raise ValueError(f'Episode evidence disagrees with evaluation row {key}')
            reset_file = initial_path(directory, *key)
            if protocol.get('save_initial_states') or reset_file.is_file():
                with np.load(reset_file, allow_pickle=False) as archive:
                    if (archive['seeds'].tolist() != protocol['seeds']
                            or len(archive['qpos']) != len(cases) or not np.isfinite(archive['qpos']).all()):
                        raise ValueError(f'Initial-state evidence disagrees with evaluation row {key}')
            result[key] = row
    return result


def write_rows(directory, rows):
    temporary = directory/'metrics.csv.tmp'
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(directory/'metrics.csv')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--task', choices=tuple(TASKS), help='Task binding for archived run configurations')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, nargs='+', required=True)
    parser.add_argument('--seed-start', type=int, default=81000)
    parser.add_argument('--count', type=int, default=100)
    parser.add_argument('--benchmarks', choices=tuple(BENCHMARKS), nargs='+', default=list(BENCHMARKS))
    parser.add_argument('--fit', type=Path, help='Switch reference using a frozen condition-specific selection')
    parser.add_argument('--mapping', choices=('original', 'fixed', 'nominal', 'recovery'))
    parser.add_argument('--archived-final', action='store_true',
                        help='Read the frozen S02 final params.pkl rather than a step directory')
    parser.add_argument('--residual-gain', type=float, default=1., help='Evaluate a historical residual-gain control')
    parser.add_argument('--save-initial-states', action='store_true', help='Retain each paired initial qpos')
    parser.add_argument('--native-workers', type=int, choices=(1, 2, 3), default=1,
                        help='Partition independent native cube callbacks across spawned workers')
    parser.add_argument('--single-decode-contact-audit', action='store_true',
                        help='Reuse the equivalent single-decode cube contact audit')
    parser.add_argument('--case-batch-size', type=int,
                        help='Save independent standalone cube rollouts in batches before scoring the panel')
    parser.add_argument('--resume', action='store_true', help='Continue an interrupted evaluation with the same protocol')
    args = parser.parse_args()
    if (args.count <= 0 or args.case_batch_size is not None and args.case_batch_size <= 0
            or len(set(args.steps)) != len(args.steps)
            or len(set(args.benchmarks)) != len(args.benchmarks)):
        parser.error('Need positive case counts and unique checkpoints and test conditions')
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name(f'.{output.name}.lock').open('a') as lock:
        flock(lock, LOCK_EX)
        evaluate(args, parser)


def evaluate(args, parser):
    jax.config.update('jax_pmap_shmap_merge', False)
    jax.config.update('jax_default_matmul_precision', 'highest')
    config = json.loads((args.run / 'run_config.json').read_text())
    if args.task and 'task' in config and config['task'] != args.task:
        raise ValueError('Archived task binding conflicts with the training configuration')
    task = args.task or config.get('task', 'cube')
    saved_protocol = args.output/'protocol.json'
    if args.resume and saved_protocol.is_file():
        args.single_decode_contact_audit |= 'contact_audit_source_sha256' in json.loads(saved_protocol.read_text())
    if task == 'S08':
        args.save_initial_states = True
    if args.native_workers != 1 and task != 'cube':
        parser.error('Native cube workers require the audited cube task')
    if args.single_decode_contact_audit and (task != 'cube' or args.native_workers != 1):
        parser.error('Single-decode contact audit requires the audited cube task without subprocess workers')
    arm = config.get('arm')
    if arm is None:
        archived_arms = {'ppo': 'pure', 'guided': 'pure', 'bc': 'pure', 'residual': 'residual'}
        arm = archived_arms.get(config['method'])
    if arm not in ('pure', 'residual'):
        raise ValueError('The checkpoint must identify a learned absolute or residual controller')
    wrap_or_three_finger = task in ('S07', 'S08')
    if (not 0. <= args.residual_gain <= 1.
            or (args.residual_gain != 1. and ((task in PAD_TASKS and not wrap_or_three_finger)
                                             or arm != 'residual' or config.get('base_checkpoint')))):
        parser.error('Gain ablation requires a standalone cube or cylinder residual policy and gain in [0, 1]')
    model, reference = Path(config.get('model', MODEL)), Path(config['reference'])
    if digest(reference) != config['reference_sha256'] or digest(model) != config['model_sha256']:
        raise ValueError('Model or reference differs from training')
    raw_reference = Path(config.get('raw_reference', RAW_REFERENCE))
    if 'raw_reference_sha256' in config and digest(raw_reference) != config['raw_reference_sha256']:
        raise ValueError('Unrefined reference differs from training')
    if bool(args.fit) != bool(args.mapping):
        parser.error('Specify --fit and --mapping together')
    if args.fit:
        fit = json.loads((args.fit / 'fit.json').read_text())
        method = fit['methods'][args.mapping]
        reference_only = wrap_or_three_finger and args.residual_gain == 0.
        fitted_hashes = {fit['source_sha256'], *(item['ref_sha256'] for item in fit['methods'].values())}
        if (fit['model_sha256'] != digest(model) or fit['task'] != task or arm != 'residual'
                or (config['reference_sha256'] != method['ref_sha256']
                    and not (reference_only and config['reference_sha256'] in fitted_hashes))):
            raise ValueError('Condition-specific fit does not reproduce the original training reference')
    parent = None
    if config.get('base_checkpoint'):
        parent_path = Path(config['base_checkpoint'])
        if digest(parent_path) != config['base_checkpoint_sha256']:
            raise ValueError('Disturbance parent checkpoint changed')
        parent = disturbance_parent(parent_path, model, reference, config['method'], task)
    seeds = list(range(args.seed_start, args.seed_start + args.count))
    batch_size = args.case_batch_size
    if batch_size is not None and (task != 'cube' or parent is not None or args.native_workers != 1):
        parser.error('Case batches require a standalone audited cube policy without subprocess workers')
    batched = batch_size is not None and batch_size < len(seeds)
    development = config.get('eval_seeds')
    if development is None:
        development = range(config['eval_start'], config['eval_start']+config['eval_count'])
    if set(seeds) & set(development):
        raise ValueError('Held-out evaluation overlaps the training development population')
    if args.archived_final:
        summary = json.loads((args.run/'summary.json').read_text())
        if (task != 'cube' or 'job_sha256' not in config or len(args.steps) != 1 or args.steps[0] <= 0
                or config['steps'] != args.steps[0] or summary['status'] != 'completed'
                or summary['job_sha256'] != config['job_sha256'] or summary['final_step'] != args.steps[0]):
            raise ValueError('Archived final weights require a completed, matching legacy budget')
        paths = {args.steps[0]: args.run/'params.pkl'}
    else:
        paths = {step: args.run / f'step_{step:09d}/params.pkl' for step in args.steps}
    hashes = {step: digest(path) for step, path in paths.items()}
    protocol = dict(run=str(args.run), reference_sha256=config['reference_sha256'], steps=args.steps,
                    checkpoint_sha256=hashes, benchmark=args.benchmarks, seeds=seeds, mapping=args.mapping,
                    fit_sha256=digest(args.fit / 'fit.json') if args.fit else None)
    if 'raw_reference' in config:
        protocol['raw_reference_sha256'] = config['raw_reference_sha256']
    if args.task:
        protocol.update(task=task, model_sha256=config['model_sha256'], training_backend=config.get('backend'),
                        evaluation_backend=jax.default_backend())
    if task in NUMERICAL_TASKS:
        protocol['numerical_policy'] = 'historical terminal-tail guard and active failure capture'
    if task == 'S08':
        protocol['scoring'] = 'archived S08 wrap and initial penetration'
    if args.archived_final:
        protocol['checkpoint_layout'] = 'archived_final'
    if args.residual_gain != 1.:
        protocol['residual_gain'] = args.residual_gain
    if args.native_workers != 1:
        protocol['native_workers'] = args.native_workers
    if args.single_decode_contact_audit:
        from orca_s03_contact_audit import SingleDecodeContactAudit

        protocol['contact_audit_source_sha256'] = digest(Path(__file__).with_name('orca_s03_contact_audit.py'))
    if args.save_initial_states:
        protocol['save_initial_states'] = True
    if args.resume and (args.output/'protocol.json').is_file():
        rows = resume_rows(args.output, protocol, task)
    else:
        args.output.mkdir(parents=True, exist_ok=args.resume)
        temporary = args.output/'protocol.json.tmp'
        if any(path != temporary for path in args.output.iterdir()):
            raise ValueError(f'Unbound evaluation files in {args.output}')
        temporary.write_text(json.dumps(protocol, indent=2) + '\n')
        temporary.replace(args.output/'protocol.json')
        rows = {}
    if batched:
        from s19_cube_replay_batches import clear_batches, replay_batches

        names = ('evaluate_s19_cube.py', 's19_cube_replay_batches.py', 'run_orca_suite_job.py', 'orca_suite_env.py',
                 'orca_native_physics.py', 'orca_s03_contact_audit.py', 'orca_contact_forces.py', 'orca_matched_env.py',
                 's19_fixed_tasks.py', 'train_orca_matched.py', 'train_orca_comparison.py')
        binding = sha256((digest(saved_protocol)+digest(args.run/'run_config.json')+str(batch_size)
                          +''.join(digest(Path(__file__).with_name(name)) for name in names)).encode()).hexdigest()
    started = time.monotonic()
    for benchmark in args.benchmarks:
        missing = {step: path for step, path in paths.items() if (benchmark, step) not in rows}
        if not missing:
            continue
        selected = reference
        if args.fit:
            candidate = fit['methods'][args.mapping]['by_condition'][benchmark]
            selected = args.fit / f'candidate_{candidate}_reference.npz'
            if digest(selected) != fit['candidates_sha256'][str(candidate)]:
                raise ValueError('Condition-specific reference was modified')
        numerical_root = args.output/'numerical_evidence'/benchmark if task in NUMERICAL_TASKS else None
        env = fixed_env(task, model, arm, selected, benchmark, audit=True,
                        shaping=config.get('shaping', 1.), pad_shaping=config.get('pad_shaping', 2.),
                        height_weight=config.get('height_weight', 0.), variant=config.get('variant', 'video'),
                        raw_reference=raw_reference, numerical_evidence=numerical_root)
        if args.single_decode_contact_audit:
            env.native = SingleDecodeContactAudit(env.native)
        if 'physics_model_sha256' in config and physics_model_digest(task, env, model) != config['physics_model_sha256']:
            raise ValueError('Derived test model differs from training')
        if args.residual_gain != 1.:
            env.residual_gain = args.residual_gain
        if parent is not None:
            from s15_controllers import DisturbanceCorrection

            env = DisturbanceCorrection(env, parent)
        net, _ = initialize_matched(env, config['seed'], config['std'])
        if task in PAD_TASKS and task != 'S08' and benchmark == 'B5_push':
            from s15_controllers import evaluator as force_pad_evaluator

            evaluate = force_pad_evaluator(env, net, seeds)
        else:
            evaluate = fixed_evaluator(task, env, net, None if batched else seeds)
        for step, path in missing.items():
            before = time.monotonic()
            params = pickle.loads(path.read_bytes())
            if numerical_root is not None:
                evidence = numerical_root/f'step_{step:09d}'
                env.native.evidence_dir = evidence
                env.native.events.clear()
            if batched:
                batches = args.output/f'.{benchmark}_{step:09d}_{binding[:16]}'
                initial, trace, evaluate_seconds = replay_batches(
                    batches, seeds, batch_size, lambda batch: jax.device_get(evaluate(params, batch)))
                before = time.monotonic()-evaluate_seconds
            elif args.native_workers == 1:
                initial, trace = jax.device_get(evaluate(params))
            else:
                from s19_cube_native_workers import partition_cube

                with partition_cube(env.native, args.native_workers):
                    initial, trace = jax.device_get(evaluate(params))
            if wrap_or_three_finger and args.residual_gain == 0. and np.any(trace['requested_residual'][trace['active']]):
                raise ValueError('The zero-gain cylinder control still requested policy corrections')
            invalid = set()
            if numerical_root is not None and env.native.events:
                active = trace['active'].copy()
                reward = trace['reward'].copy()
                for item in env.native.events:
                    index = item['batch_index'][0]
                    tick = int(round(item['incoming_time']/env.dt))
                    if not (0 <= tick < active.shape[1] and active[index, tick]):
                        raise ValueError('Numerical event did not occur in an active physical episode')
                    item.update(seed=seeds[index], step_index=tick)
                    active[index, tick:] = False
                    reward[index, tick:] = 0.
                    invalid.add(index)
                trace.update(active=active, reward=reward)
                (evidence/'events.json').write_text(json.dumps(env.native.events, indent=2)+'\n')
            row, episodes = fixed_scores(task, trace, env, seeds)
            if numerical_root is not None:
                for i, episode in enumerate(episodes):
                    episode['physics_invalid'] = i in invalid
                    if i in invalid and episode['clean_success30']:
                        raise ValueError('An invalid numerical episode cannot pass')
                row['numerical_invalid'] = len(invalid)
                row['clean_success30_upper'] = row['clean_success30'] + len(invalid)/len(seeds)
            if benchmark == 'B5_push':
                if task in PAD_TASKS:
                    trace['push'] = trace['applied_force']
                updates = [event(trace, i, env) for i in range(len(seeds))]
                forbidden, depth = ('forbidden', 'penetration_m') if task in PAD_TASKS else (
                    'substep_forbidden', 'post_release_penetration_m')
                fractions = [update['recovered'] and not episode[forbidden] and episode[depth] <= .003
                             for update, episode in zip(updates, episodes)]
                for episode, update, recovered in zip(episodes, updates, fractions):
                    episode.update(update, clean_recovery=recovered)
                clean_recovery = float(np.mean(fractions))
            else:
                clean_recovery = None
            del trace
            row.update(step=step, benchmark=benchmark, count=len(seeds), clean_recovery=clean_recovery,
                       elapsed_sec=time.monotonic()-before)
            path = episode_path(args.output, benchmark, step)
            temporary = path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(episodes, indent=2) + '\n')
            temporary.replace(path)
            # Cube replays already produce qpos. Save it without changing the
            # frozen score protocol, so older committed panels can still resume.
            if args.save_initial_states or task == 'cube':
                if not np.isfinite(initial).all() or len(initial) != len(seeds):
                    raise ValueError(f'Invalid initial states for {benchmark} at {step}')
                path = initial_path(args.output, benchmark, step)
                temporary = path.with_suffix('.tmp.npz')
                np.savez_compressed(temporary, qpos=initial, seeds=seeds)
                temporary.replace(path)
            rows[benchmark, step] = row
            write_rows(args.output, list(rows.values()))
            if batched:
                clear_batches(batches, seeds, batch_size)
            print(benchmark, step, row['clean_success30'], clean_recovery, flush=True)
    complete = args.output/'complete.json'
    temporary = complete.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(dict(evaluations=len(rows), episodes=len(rows)*len(seeds),
                       elapsed_sec=time.monotonic()-started,
                       evaluation_sec=sum(float(row['elapsed_sec']) for row in rows.values())), stream, indent=2)
    temporary.replace(complete)


if __name__ == '__main__':
    main()
