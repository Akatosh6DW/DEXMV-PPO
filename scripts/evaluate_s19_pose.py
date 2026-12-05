"""Evaluate S09/S10 checkpoint curves on their original independent cases."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import pickle

import numpy as np

from run_s19_guidance_history import save

ROOT = Path(__file__).resolve().parents[1]/'artifacts/orca_benchmark_suite'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def build_environment(task, run, config, stratum, reference_only=False):
    module = __import__(f'run_{task.lower()}_job')
    arm = 'residual' if config['method'] == 'residual' and not reference_only else 'pure'
    if task == 'S09':
        directory = Path(config['input'])
        model, reference = directory/'model.xml', directory/'reference.npz'
        env = module.OrcaS09Grasp(model, arm, reference if arm == 'residual' or reference_only else None,
                                  approach_weight=config['approach_weight'],
                                  coverage_weight=config['coverage_weight'], orientation_mode=stratum)
        expected_reference = config['reference_sha256']
    else:
        model, reference = ROOT/'S10/inputs/model.xml', Path(config['selection'])
        if digest(ROOT/'S09/inputs/reference.npz') != config['reference_sha256']:
            raise ValueError('The alignment bank differs from training')
        env = module.OrcaS10Grasp(model, json.loads(reference.read_text()), arm)
        expected_reference = config['selection_sha256']
    if digest(model) != config['model_sha256'] or digest(reference) != expected_reference:
        raise ValueError('The model or source trajectory differs from training')
    mapping = run/'s19_mapping.json'
    mapped_sha = None
    if mapping.is_file():
        meta = json.loads(mapping.read_text())
        fit = Path(meta['fit'])
        mapped = fit.with_name(f"{meta['mode']}_reference.npz")
        if meta['task'] != task or digest(fit) != meta['fit_sha256'] or digest(mapped) != meta['mapped_reference_sha256']:
            raise ValueError('Frozen mapping differs from training')
        with np.load(mapped, allow_pickle=False) as arrays:
            ctrl = arrays['ctrl'] if task == 'S09' else arrays['ctrl'][0]
        if ctrl.shape != env.reference_ctrl.shape or not np.isfinite(ctrl).all():
            raise ValueError('The mapped trajectory does not match the original hand')
        env.reference_ctrl = module.jp.asarray(ctrl)
        mapped_sha = digest(mapped)
    net, _ = module.initialize_matched(env, config['seed'], config['std'])
    return module.evaluator(env, net, reference=reference_only), module, mapped_sha


def archived_reset_file(task, stratum):
    run = ROOT/task/'eval'/(f'{stratum}/reference' if task == 'S09' else 'reference_s0')
    return run/'step_000000000/initial_states.npz'


def replay_prefix(path, protocol, limit):
    if not path.is_file():
        return [], [], 0.
    saved = json.loads(path.read_text())
    episodes, fingerprints = saved['episodes'], saved['initial_qpos_sha256']
    count = len(episodes)
    reset_delta = saved['max_archived_qpos_delta']
    if (saved['protocol'] != protocol or saved['evaluator_sha256'] != digest(Path(__file__))
            or not 0 < count <= limit or count % protocol['batch']
            or len(fingerprints) != count or any(len(h) != 64 for h in fingerprints)
            or [row['seed'] for row in episodes] != protocol['seeds'][:count]
            or not 0. <= reset_delta <= 2e-7):
        raise ValueError(f'Incomplete replay does not match the frozen checkpoint: {path}')
    return episodes, fingerprints, reset_delta


def evaluate(args, run, policy, stratum, seed_start, count, *, published_s10_resets=False):
    config = json.loads((run/'run_config.json').read_text())
    seeds = list(range(seed_start, seed_start+count))
    if set(seeds).intersection(range(config['eval_start'], config['eval_start']+config['eval_count'])):
        raise ValueError('The frozen test reset set overlaps training evaluation')
    batch = config['eval_batch']
    if count % batch:
        raise ValueError('The test count must align with the original evaluation batch size')
    anchor = None
    if args.verify_archived_resets:
        archived = archived_reset_file(args.task, stratum)
        with np.load(archived, allow_pickle=False) as reset:
            if reset['seeds'].tolist() != seeds:
                raise ValueError('Independent resets use different seeds than the archive')
            anchor = reset['qpos']
    case_ids = None
    if published_s10_resets:
        from s19_s10_release_history import CASE_FILE_SHA, fingerprints
        case_ids = fingerprints(seeds)
    evaluator, module, mapped_sha = build_environment(args.task, run, config, stratum, args.reference_only)
    summarize = module.summarize
    if args.full_path_audit:
        from run_s10_quality_job import quality_summary

        summarize = quality_summary
    destination = args.output/policy/stratum
    destination.mkdir(parents=True, exist_ok=True)
    jax = module.jax
    for step in args.steps:
        checkpoint = run/f'step_{step:09d}/params.pkl'
        path = destination/f'step_{step:09d}.json'
        partial = destination/f'.step_{step:09d}.partial.json'
        protocol = dict(task=args.task, stratum=stratum, seeds=seeds, batch=batch, step=step,
                        checkpoint_sha256=digest(checkpoint), mapped_reference_sha256=mapped_sha,
                        checkpoint=str(checkpoint.resolve()), training_backend=config['backend'],
                        evaluation_backend=jax.default_backend(),
                        archived_protocol_sha256=digest(ROOT/args.task/'protocol.json'))
        if case_ids is not None:
            protocol['s10_cpu_case_file_sha256'] = CASE_FILE_SHA
        if args.reference_only:
            protocol['reference_only'] = True
        if args.full_path_audit:
            protocol['full_path_audit'] = True
        if anchor is not None:
            protocol['archived_initial_qpos_sha256'] = digest(archived)
        if path.is_file():
            saved = json.loads(path.read_text())
            if saved['protocol'] != protocol or [r['seed'] for r in saved['episodes']] != seeds:
                raise ValueError(f'Existing evaluation does not match protocol: {path}')
            if case_ids is not None and saved['initial_qpos_sha256'] != case_ids:
                raise ValueError(f'Committed CPU cases differ from S10 release: {path}')
            partial.unlink(missing_ok=True)
            continue
        params = pickle.loads(checkpoint.read_bytes())
        episodes, initial_rows, max_reset_delta = replay_prefix(partial, protocol, count)
        if case_ids is not None and initial_rows != case_ids[:len(episodes)]:
            raise ValueError(f'Partial CPU cases differ from S10 release: {partial}')
        for index in range(len(episodes), count, batch):
            ids = seeds[index:index+batch]
            initial, trace = jax.device_get(evaluator(params, module.jp.asarray(ids, module.jp.int32)))
            if not np.isfinite(initial).all() or not all(np.isfinite(value).all() for value in trace.values()):
                raise FloatingPointError('Nonfinite heldout simulation')
            if anchor is not None:
                expected = anchor[index:index+batch]
                np.testing.assert_allclose(initial, expected, atol=2e-7, rtol=0.)
                max_reset_delta = max(max_reset_delta, float(np.max(np.abs(initial-expected))))
            summary, rows = summarize(trace, ids)
            if summary['released_rope_force_n'] != 0.:
                raise ValueError('The object received support after release')
            episodes.extend(rows)
            batch_ids = [sha256(x.tobytes()).hexdigest() for x in initial]
            if case_ids is not None and batch_ids != case_ids[index:index+batch]:
                raise ValueError(f'New S10 CPU resets differ from the published cases at {index}')
            initial_rows.extend(batch_ids)
            save(partial, dict(protocol=protocol, evaluator_sha256=digest(Path(__file__)),
                               initial_qpos_sha256=initial_rows, episodes=episodes,
                               max_archived_qpos_delta=max_reset_delta))
        successes = sum(row['success30'] for row in episodes)
        record = dict(protocol=protocol, initial_qpos_sha256=initial_rows, episodes=episodes, success30=successes)
        if anchor is not None:
            record['max_archived_qpos_delta'] = max_reset_delta
        save(path, record)
        partial.unlink(missing_ok=True)
        print(policy, stratum, step, successes, '/', count, flush=True)
    evaluator.clear_cache()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('S09', 'S10'), required=True)
    parser.add_argument('--run', type=Path, nargs='+', required=True)
    parser.add_argument('--steps', type=int, nargs='+', required=True)
    parser.add_argument('--strata', nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-only', action='store_true')
    parser.add_argument('--full-path-audit', action='store_true')
    resets = parser.add_mutually_exclusive_group()
    resets.add_argument('--verify-archived-resets', action='store_true')
    resets.add_argument('--published-s10-resets', action='store_true', help='Require byte-identical published S10 CPU cases')
    args = parser.parse_args()
    if args.published_s10_resets and args.task != 'S10':
        parser.error('Published CPU case verification applies to S10')
    if len({run.name for run in args.run}) != len(args.run):
        parser.error('Give each paired run a distinct name')
    protocol = json.loads((ROOT/args.task/'protocol.json').read_text())
    strata = protocol['test_strata'] if args.task == 'S09' else {'aligned': protocol['test']}
    selected = args.strata or list(strata)
    if set(selected).difference(strata) or sorted(set(args.steps)) != args.steps:
        parser.error('Select frozen strata and strictly increasing checkpoint steps')
    if args.reference_only and args.steps != [0]:
        parser.error('The reference-only controller has no PPO training checkpoints')
    if args.full_path_audit and args.task != 'S10':
        parser.error('The wrist acquisition audit applies to S10')
    for run in args.run:
        for step in args.steps:
            checkpoint = run/f'step_{step:09d}/params.pkl'
            if not checkpoint.is_file():
                parser.error(f'Missing checkpoint before starting the paired replay: {checkpoint}')
    for run in args.run:
        for stratum in selected:
            evaluate(args, run, run.name, stratum, *strata[stratum], published_s10_resets=args.published_s10_resets)
    for stratum in selected:
        anchor = None
        for run in args.run:
            for step in args.steps:
                path = args.output/run.name/stratum/f'step_{step:09d}.json'
                fingerprints = json.loads(path.read_text())['initial_qpos_sha256']
                if anchor is not None and anchor != fingerprints:
                    raise ValueError(f'Independent runs did not reset to byte-identical qpos: {path}')
                anchor = fingerprints


if __name__ == '__main__':
    main()
