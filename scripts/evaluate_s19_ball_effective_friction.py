"""Replay S19 ball mappings on the registered S17 effective-friction challenge."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
import traceback

import mujoco
import numpy as np

from evaluate_s17_effective_friction import effective_model, protocol as historical_protocol
from probe_s17_ball import load_plan, save_json
from report_s19_ball import read_cases, scores
from report_s19_cube import paired
from run_s19_ball_matrix import REFERENCE
from s12_physics_pool import PhysicsPool
from s12_physics_worker import read_message, write_message
from s17_formal_control import HELDOUT
from s17_formal_replay import SWEEP, condition_args, evaluate, evaluate_one, load_layers
import s19_ball_worker
from train_s17_formal import PLAN


OUTCOMES = ('delivery', 'sustained', 'strict_hold', 'full_quality', 'numerical_ok')
TERMINAL = {'base': 163840, 'adapt': 61440}


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def historical_cases(material, manifest, path):
    root = REFERENCE/material
    results = root/'heldout_effective_friction'
    lock_path = root/'evaluation_lock.json'
    lock = read(lock_path)
    expected = dict(protocol_sha256=digest(path), weight_lock_sha256=digest(lock_path),
                    conditions=len(manifest['cases'][material]))
    if (read(results/'complete.json') != expected or lock['heldout'] != list(HELDOUT)
            or lock['protocol_sha256'] != manifest['original_protocol_sha256']):
        raise ValueError('Unbound historical effective-friction report')
    panels = {}
    for case in manifest['cases'][material]:
        path = results/case
        if case.startswith(('pure_', 'bc_', 'residual_')):
            name, step, _ = case.split('/')
            checkpoint = root/name/f'step_{step}'/'params.pkl'
            if digest(checkpoint) != lock['weights'][str(checkpoint.relative_to(REFERENCE))]:
                raise ValueError(f'Historical policy changed for {case}')
            if name.endswith('_adapt'):
                parent = root/name.replace('_adapt','_base')/'step_000163840'/'params.pkl'
                if digest(parent) != lock['weights'][str(parent.relative_to(REFERENCE))]:
                    raise ValueError(f'Historical parent changed for {case}')
        panel = read_cases(path/'episodes.json', list(HELDOUT))
        summary = read(path/'summary.json')
        if summary['count'] != len(HELDOUT) or any(
                sum(row[key] for row in panel)/len(HELDOUT) != summary[key] for key in OUTCOMES):
            raise ValueError(f'Historical episode evidence disagrees at {path}')
        panels[case] = panel
    return panels


def model(path, material, mapping):
    plan = load_plan(path)
    reference = effective_model(plan, material)
    mapped = s19_ball_worker.make_sim(plan, condition_args(material, 'compound'), mapping)
    a, b = reference.model, mapped.model
    if (a.ngeom != b.ngeom or a.nu != b.nu or reference.ball_geom != mapped.ball_geom
            or [a.geom(i).name for i in range(a.ngeom)] != [b.geom(i).name for i in range(b.ngeom)]):
        raise ValueError('S19 video timing changed the registered friction scene')
    b.geom_friction[:] = a.geom_friction
    return mapped


def worker():
    mujoco.set_mju_user_warning(lambda message: print(message, file=sys.stderr, flush=True))
    config = read_message(sys.stdin.buffer)
    write_message(sys.stdout.buffer, dict(ready=True, config=config))
    while True:
        try:
            task, cases = read_message(sys.stdin.buffer)
        except EOFError:
            return
        try:
            if task != 'evaluate':
                raise ValueError(task)
            for path, material, condition, *_ in cases:
                key = path, material, condition
                if condition != 'compound':
                    raise ValueError('The effective-friction panel is compound')
                if key not in SWEEP:
                    SWEEP[key] = model(path, material, config['mapping'])
            write_message(sys.stdout.buffer, dict(result=[evaluate_one(case) for case in cases]))
        except Exception:
            write_message(sys.stdout.buffer, dict(error=traceback.format_exc()))


def settings(fit, material, mode):
    context = f'{material}_s17'
    mapping = fit['methods'][mode]['mapping'][context]
    ident = fit['methods'][mode]['by_context'][context]
    from s19_ball_recovery_labels import MAPPINGS
    if tuple(mapping) != MAPPINGS[ident]:
        raise ValueError('Unexpected fitted mapping')
    return mapping


def weights(run, mode, material, repeat, stage, step, mapping, fit_path):
    folder = run/material/f'{mode}_s{repeat}_{stage}'
    saved = read(folder/'s19_mapping.json')
    cfg = read(folder/'config.json')
    original = REFERENCE/material/f'residual_s{repeat}_{stage}'
    archived = read(original/'config.json')
    if (saved['mode'] != mode or saved['mapping'] != mapping or saved['fit_sha256'] != digest(fit_path)
            or saved['worker_sha256'] != digest(s19_ball_worker.__file__)
            or (folder/'model.xml').read_bytes() != (original/'model.xml').read_bytes()
            or any(cfg[key] != archived[key] for key in ('method','seed','material','steps','num_envs','course'))):
        raise ValueError(f'Unmatched retargeted policy {folder}')
    checkpoint = folder/f'step_{step:09d}'/'params.pkl'
    parent = Path(cfg['parent']) if cfg['parent'] else None
    if bool(parent) != (stage == 'adapt') or (parent and digest(parent) != saved['parent_sha256']):
        raise ValueError(f'Unexpected parent PPO at {folder}')
    return checkpoint, parent


def section(pool, root, material, name, checkpoint, parent, controls, manifest, mapping, fit_path):
    path = root/material/name
    path.mkdir(parents=True, exist_ok=True)
    provenance = dict(mapping=mapping, source_protocol_sha256=digest(manifest),
                      fit_sha256=digest(fit_path), seeds=list(HELDOUT),
                      checkpoint_sha256=digest(checkpoint) if checkpoint else None,
                      parent_sha256=digest(parent) if parent else None,
                      ball_worker_sha256=digest(s19_ball_worker.__file__),
                      scorer_sha256=digest(__file__))
    protocol_path = path/'protocol.json'
    if protocol_path.is_file() and read(protocol_path) != provenance:
        raise ValueError(f'Changed S19 effective-friction recipe at {path}')
    if not protocol_path.is_file():
        save_json(protocol_path, provenance)
    if not (path/'summary.json').is_file():
        evaluate(pool, plan=PLAN, material=material, condition='compound', method='residual',
                 layers=load_layers(checkpoint), parent=load_layers(parent), seeds=HELDOUT,
                 directory=path, traces=False)
    rows = read_cases(path/'episodes.json', list(HELDOUT))
    summary = read(path/'summary.json')
    if summary['count'] != len(rows) or any(
            sum(row[key] for row in rows)/len(rows) != summary[key] for key in OUTCOMES):
        raise ValueError(f'Incomplete S19 panel at {path}')
    comparisons = {arm: {key: paired(scores(rows,key),scores(old,key)) for key in OUTCOMES}
                   for arm,old in controls.items()}
    counts = {key: sum(row[key] for row in rows) for key in OUTCOMES}
    report = dict(cases=len(rows), scores=counts, comparisons=comparisons,
                  archival_counts={arm: {key:sum(row[key] for row in old) for key in OUTCOMES}
                                   for arm,old in controls.items()})
    save_json(path/'comparison.json', report)
    print(material, name, counts['sustained'], report['archival_counts'], flush=True)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--materials', nargs='+', choices=('rigid','soft'), default=['rigid','soft'])
    parser.add_argument('--repeats', nargs='+', type=int, choices=(0,1,2), default=[0,1,2])
    parser.add_argument('--modes', nargs='+', choices=('recovery','nominal'), default=['recovery','nominal'])
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--archive-only', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error('Use one to four native physics workers')
    manifest = REFERENCE/'effective_friction_protocol.json'
    frozen = read(manifest)
    if frozen != historical_protocol():
        raise ValueError('Historical friction protocol differs from the registered source')
    fit = read(args.fit)
    if fit['source_sha256'] != digest(PLAN):
        raise ValueError('The S19 fit was created from a different ball source')
    args.output.mkdir(parents=True, exist_ok=True)
    aggregate = {}
    for material in args.materials:
        controls = historical_cases(material, frozen, manifest)
        print('AUDITED', material, len(controls), len(HELDOUT), flush=True)
        if args.archive_only:
            continue
        for mode in args.modes:
            mapping = settings(fit, material, mode)
            pool = PhysicsPool(dict(mapping=mapping), args.workers, Path(__file__))
            try:
                prior_controls = {name: controls[f'{name}/compound']
                                  for name in ('reference','linear_reference')}
                name = f'{mode}_zero'
                aggregate[f'{material}/{name}'] = section(pool, args.output, material, name, None, None,
                    prior_controls, manifest, mapping, args.fit)
                for repeat in args.repeats:
                    for stage, step in TERMINAL.items():
                        name = f'{mode}_s{repeat}_{stage}'
                        checkpoint, parent = weights(args.runs, mode, material, repeat, stage, step,
                                                     mapping, args.fit)
                        comparators = {arm: controls[f'{arm}_s{repeat}_{stage}/{step:09d}/compound']
                                       for arm in ('residual','bc','pure')}
                        aggregate[f'{material}/{name}'] = section(pool, args.output, material, name,
                            checkpoint, parent, comparators, manifest, mapping, args.fit)
            finally:
                pool.close()
    if not args.archive_only:
        save_json(args.output/'comparison.json', dict(evaluated=aggregate, stages=list(TERMINAL),
                                                      repeats=args.repeats, modes=args.modes))


if __name__ == '__main__':
    worker() if len(sys.argv) == 1 else main()
