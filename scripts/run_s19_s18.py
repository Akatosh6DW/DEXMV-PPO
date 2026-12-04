"""Rerun the locked S18 feedback, label fitting, and holdouts with S19 mapping."""

from argparse import ArgumentParser, Namespace
from contextlib import ExitStack
import json
from itertools import product
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

import s18_study as study
from report_s18_study import BASELINES, read_test, summarize, transfer, validate_physical
from report_s19_cube import convergence
from s12_physics_pool import PhysicsPool


HISTORY = study.STUDY
SUITE = HISTORY.parent.parent
OUTPUT = SUITE/'S19/S18'
MAP_ROOT = SUITE/'S19/ball'
FIT = MAP_ROOT/'S17_map_R1/fit.json'
WORKER = Path(__file__).with_name('s19_s18_worker.py')
CHECKPOINTS = (0, 4096, 8192)
TRAIN_SEEDS = (701, 702, 703)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def map_protocol():
    fit = read(FIT)
    if fit['source_sha256'] != study.digest(study.PLAN):
        raise ValueError('S19 and S18 use different KIT source trajectories')
    costs = {}
    for suffix, directory in (('train', 'S17_map_train'), ('valid', 'S17_map_valid')):
        labels = MAP_ROOT/directory
        if study.digest(labels/'labels.jsonl') != fit[f'{suffix}_labels_sha256']:
            raise ValueError(f'Prior S19 mapping labels changed: {labels}')
        costs[suffix] = read(labels/'complete.json')['simulator_control_steps']
    return dict(mapping_fit_sha256=study.digest(FIT), source_plan_sha256=study.digest(study.PLAN),
                worker_sha256=study.digest(WORKER), shared_mapping_control_steps=costs,
                mappings={material: fit['methods']['recovery']['mapping'][f'{material}_s17']
                          for material in ('soft', 'rigid')})


def replacement_pool(mapping):
    def create(_config, workers, _worker_path):
        return PhysicsPool(dict(mappings=mapping['mappings']), workers, WORKER)
    return create


def rerun_policy(seed, mapping, workers):
    from train_s18_recovery import train

    base = read(HISTORY/f'ppo_{seed}/config.json')
    if base['workers']*base['rounds']*base['horizon'] != CHECKPOINTS[-1] or base['contexts'] != list(study.TRAIN):
        raise ValueError(f'Historical PPO recipe changed: {seed}')
    out = OUTPUT/f'ppo_{seed}'
    args = Namespace(**dict(base, output=out))
    config = dict(base, output=str(out), mapping=mapping, physics_workers=workers)
    if (out/'summary.json').exists():
        if read(out/'config.json') != config:
            raise ValueError(f'Settled PPO configuration changed: {out}')
    else:
        if out.exists():
            out.rename(out.with_name(f'{out.name}.partial.{time.time_ns()}'))
        out.mkdir(parents=True)
        write(out/'config.json', config)
        pool = replacement_pool(mapping)({}, workers, WORKER)
        try:
            train(args, pool)
        finally:
            pool.close()
    result = read(out/'summary.json')
    if result['evaluation_policy'] != CHECKPOINTS[-1] or any(
            not (out/f'policy_{step:06d}.npz').is_file() for step in CHECKPOINTS):
        raise ValueError(f'Missing registered PPO budget or checkpoints: {out}')


def profiles(output, specs, policy, workers, mode, upstream, mapping=None):
    resume = (output/'protocol.json').exists()
    if not (output/'complete.json').exists():
        factory = study.PhysicsPool if mapping is None else replacement_pool(mapping)
        with patch.object(study, 'PhysicsPool', factory):
            study.run_profiles(output, specs, policy, workers, mode, upstream, resume)
    actual = read(output/'protocol.json')
    if (actual['policy_sha256'] != study.digest(policy) or actual['upstream'] != upstream
            or actual['cases'] != json.loads(json.dumps(specs)) or actual['mode'] != mode):
        raise ValueError(f'Profile coverage is bound to a different protocol: {output}')
    saved = study.read_profiles(output)
    if [item['spec'] for item in saved] != actual['cases']:
        raise ValueError(f'Incomplete profile suite: {output}')
    return saved


def train_and_lock(mapping, workers):
    for seed in TRAIN_SEEDS:
        rerun_policy(seed, mapping, workers)
    policy = OUTPUT/'ppo_701/policy_008192.npz'
    names = ('train-data', 'valid-data', 'tight-train-data', 'tight-valid-data')
    for name in names:
        split = name.removeprefix('tight-').split('-')[0]
        contexts, seeds = study.SPLITS[split]
        caps = study.TIGHT_CAPS if name.startswith('tight-') else (0., *study.CAPS)
        specs = [(ctx, c, seed, caps) for ctx, c, seed in product(contexts, range(len(study.CANDIDATES)), seeds)]
        profiles(OUTPUT/name, specs, policy, workers, name, dict(mapping=mapping), mapping)
    rankers = OUTPUT/'rankers'
    if not (rankers/'rankers.json').is_file():
        if rankers.exists():
            rankers.rename(rankers.with_name(f'rankers.partial.{time.time_ns()}'))
        study.train_rankers(*(OUTPUT/name for name in names), rankers)
    lock = OUTPUT/'evaluation_lock.json'
    if not lock.exists():
        pending = lock.with_name(f'pending_lock_{time.time_ns()}.json')
        with patch.object(study, 'STUDY', OUTPUT):
            study.freeze_study(rankers, pending)
        content = dict(read(pending), mapping=mapping)
        write(lock, content)
        pending.unlink()
    with patch.object(study, 'STUDY', OUTPUT):
        saved, digest = study.check_freeze(rankers)
    if saved['mapping'] != mapping:
        raise ValueError('The evaluation lock does not match the selected mapping')
    return saved, digest


def run_holdouts(lock, lock_hash, mapping, workers):
    for fit_seed in study.FIT_SEEDS:
        selection = lock['selections'][str(fit_seed)]
        upstream = dict(lock_sha256=lock_hash, ranked=selection, seed=fit_seed)
        policy = OUTPUT/f'ppo_{fit_seed-100}/policy_008192.npz'
        profiles(OUTPUT/f'test_{fit_seed}', study.test_specs(selection), policy, workers, 'test', upstream, mapping)
    return read_test(OUTPUT, lock, lock_hash)


def paired_curves(lock, lock_hash, mapped_data, previous, history_lock, history_hash, mapping, workers):
    contexts, tests = study.SPLITS['test']
    cap = .04
    details = {}
    for tag, directory, data, selection_lock, label_sha, selected_mapping in (
            ('original', HISTORY, previous, history_lock, history_hash, None),
            ('recovery_R1', OUTPUT, mapped_data, lock, lock_hash, mapping)):
        for repeat in study.FIT_SEEDS:
            selected = {row['context']: row['phase'] for row in selection_lock['selections'][str(repeat)]
                        if row['cap'] == cap}
            specs = [(context, selected[context], seed, (cap,)) for context, seed in product(contexts, tests)]
            curves = {context: [] for context in contexts}
            for step in CHECKPOINTS[:-1]:
                path = OUTPUT/'independent_convergence'/tag/f's{repeat}_{step}'
                policy = directory/f'ppo_{repeat-100}/policy_{step:06d}.npz'
                rows = study.index(profiles(path, specs, policy, workers, 'curve',
                                            dict(lock_sha256=label_sha, seed=repeat, step=step), selected_mapping))
                for context in contexts:
                    chosen = [rows[context, seed, selected[context], True, cap] for seed in tests]
                    for row in chosen:
                        validate_physical(row, context)
                    curves[context].append(sum(row['sustained'] for row in chosen))
            for context in contexts:
                curves[context].append(sum(data[repeat, context, cap, 'phase', seed][0]['sustained'] for seed in tests))
            details[f'{tag}/{repeat}'] = dict(successes=curves, convergence={
                context: convergence(np.asarray(CHECKPOINTS), np.asarray(counts)/len(tests), .75)
                for context, counts in curves.items()})
    return dict(steps=CHECKPOINTS, cap=cap, cases_per_context=len(tests), curves=details)


def ball(history_lock, history_hash, previous, workers):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    mapping = map_protocol()
    lock, lock_hash = train_and_lock(mapping, workers)
    data, coverage, selections = run_holdouts(lock, lock_hash, mapping, workers)
    rows = []
    cases = study.SPLITS['test'][1]
    for context, cap, method in product(study.TEST, study.EVAL_CAPS, BASELINES):
        keys = [(seed, context, cap, method, reset) for seed, reset in product(study.FIT_SEEDS, cases)]
        pairs = [(int(data[k][0]['sustained']), int(previous[k][0]['sustained'])) for k in keys]
        rows.append(dict(context=context, cap=cap, method=method, cases=len(pairs),
                         mapped=sum(a for a, _ in pairs), historical=sum(b for _, b in pairs),
                         gained=sum(a > b for a, b in pairs), lost=sum(a < b for a, b in pairs)))
    development = {seed: dict(recovery_R1=read(OUTPUT/f'ppo_{seed}/summary.json'),
                              original=read(HISTORY/f'ppo_{seed}/summary.json')) for seed in TRAIN_SEEDS}
    costs = {name: dict(recovery_R1=read(OUTPUT/name/'complete.json'),
                       original=read(HISTORY/name/'complete.json'))
             for name in ('train-data', 'valid-data', 'tight-train-data', 'tight-valid-data')}
    write(OUTPUT/'ball_results.json', dict(mapped_lock=lock_hash, historical_lock=history_hash,
         mapping=mapping, aggregate=summarize(data), selections=selections, paired=rows,
         physical_rollouts=coverage, ppo_development=development, label_costs=costs))
    curves = paired_curves(lock, lock_hash, data, previous, history_lock, history_hash, mapping, workers)
    write(OUTPUT/'independent_convergence.json', curves)


def cylinder(workers=1):
    import s18_dexmv_transfer as historical
    from s15_parallel_native import partition_native
    from s19_ppo_resume import instrument

    contact_fit = SUITE/'S19/S14/map_R1/fit.json'
    mapping = read(contact_fit)
    reference = contact_fit.with_name('recovery_reference.npz')
    if mapping['methods']['recovery']['ref_sha256'] != study.digest(reference):
        raise ValueError('Changed S19 cylinder map')
    lock, lock_hash = read(OUTPUT/'evaluation_lock.json'), study.digest(OUTPUT/'evaluation_lock.json')
    with patch.object(study, 'STUDY', OUTPUT):
        study.check_freeze(OUTPUT/'rankers')
    target = OUTPUT/'dexmv_test'
    if not (target/'complete.json').is_file():
        args = ['--output', str(target), '--rankers', str(OUTPUT/'rankers')]
        if (target/'protocol.json').exists():
            args.append('--resume')
        with ExitStack() as resources, patch.object(sys, 'argv', [sys.argv[0], *args]):
            def parallel_evaluator(env, frozen, keys):
                resources.enter_context(partition_native(env.native, workers))
                return historical.evaluator(env, frozen, keys)

            evaluate, _ = instrument(historical.main, (
                ('    env = make_env(', '    original_reference = reference\n'
                 '    if contact_mapping["model_sha256"] != digest(model) or '
                 'contact_mapping["source_sha256"] != digest(original_reference):\n'
                 '        raise ValueError("S19 contact fit differs from the original transfer scene")\n'
                 '    reference = mapped_reference\n'
                 '    env = make_env('),
                ('        check_freeze(args.rankers)', '        already_checked_lock(args.rankers)'),
                ('    path = args.output/"protocol.json"', '    protocol.update(mapping_fit_sha256=fit_sha256, '
                 'original_reference_sha256=digest(original_reference), ball_lock_sha256=ball_lock_sha256)\n'
                 '    path = args.output/"protocol.json"'),
            ), mapped_reference=reference, contact_mapping=mapping, fit_sha256=study.digest(contact_fit),
                ball_lock_sha256=lock_hash, already_checked_lock=lambda _: lock, evaluator=parallel_evaluator)
            evaluate()
    rows, details = transfer(target)
    original, source = transfer(HISTORY/'dexmv_test_parallel')
    write(OUTPUT/'dexmv_results.json', dict(mapped=rows, historical=original, mapped_cost=details, historical_cost=source))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('audit', 'ball', 'cylinder'), required=True)
    parser.add_argument('--physics-workers', type=int, choices=(1, 2), default=2)
    parser.add_argument('--cylinder-workers', type=int, choices=(1, 2, 4), default=1)
    args = parser.parse_args()
    if args.stage == 'cylinder':
        return cylinder(args.cylinder_workers)
    lock, lock_hash = study.check_freeze(HISTORY/'rankers')
    previous, coverage, _ = read_test(HISTORY, lock, lock_hash)
    if args.stage == 'audit':
        print('Verified S18 original physical rollouts', coverage, 'total', sum(coverage.values()))
        print('Frozen R1 material mapping', map_protocol())
    else:
        ball(lock, lock_hash, previous, args.physics_workers)


if __name__ == '__main__':
    main()
