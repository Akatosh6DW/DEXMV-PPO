"""Replay paired native Orca R09 held-out and R10/R11 repeatability tests."""

from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import pickle

import jax
import jax.numpy as jp
import numpy as np

from run_s19_guidance_history import SOURCE, digest, read, save
from run_s19_residual_history import ARCHIVE, ARMS, FAMILIES, SHAPES
from s19_guidance_scoring import TRACE_FIELDS, check_trace
from s19_residual_history_entry import evaluator
from train_orca_residual import OrcaResidualGrasp, initialize_zero_mean, summarize


def make_jobs(root, panel):
    if panel == 'R10_priors':
        return [dict(shape=shape, arm=arm, seed=0, kind='zero', step=0, checkpoint=None)
                for shape in SHAPES for arm in ('residual', 'recovery')]
    family = root/FAMILIES[-1]
    curves = read(family/'comparison.json')['curves']
    jobs = []
    for name, row in sorted(curves.items(), key=lambda item: (item[1]['shape'], item[1]['arm'])):
        shape, arm, seed = (row[key] for key in ('shape', 'arm', 'seed'))
        if panel == 'R09':
            points = [('selected', row['selected_step']), ('terminal', row['terminal_step'])]
        elif panel == 'R10' and shape == 'cube' and seed == 0:
            points = [('selected_repeat', row['selected_step'])]
        elif panel == 'R11' and (shape, seed) == ('cuboid', 1) and arm in ('residual', 'recovery'):
            points = [('terminal_repeat', row['terminal_step'])]
        else:
            continue
        for kind, step in points:
            checkpoint = family/name/f'step_{step:09d}'/'params.pkl'
            jobs.append(dict(shape=shape, arm=arm, seed=seed, kind=kind, step=step, checkpoint=checkpoint))
    return jobs


def dispatch(jobs, root, mapped, seeds):
    root.mkdir(parents=True, exist_ok=True)
    net, baseline = initialize_zero_mean(0, .7)
    create_evaluator = evaluator()

    @lru_cache(maxsize=1)
    def build(shape, arm, zero):
        env = OrcaResidualGrasp(ARCHIVE/f'models/{shape}.xml', arm if arm == 'pure' else 'residual',
                                mapped if arm == 'recovery' else SOURCE, .08)
        jax.clear_caches()
        return env, create_evaluator(env, net, None, zero)

    rows = []
    reset_states = {}
    for job in jobs:
        shape, arm, seed, kind, step, checkpoint = (job[key] for key in
                                                   ('shape','arm','seed','kind','step','checkpoint'))
        zero = kind == 'zero'
        folder = root/f'{shape}_{arm}_seed{seed}_{kind}'
        folder.mkdir(exist_ok=True)
        details = dict(seeds=seeds, shape=shape, arm=arm, seed=seed, kind=kind, steps=step,
                       reference_sha256=digest(mapped if arm=='recovery' else SOURCE),
                       checkpoint_sha256=digest(checkpoint) if checkpoint else None)
        report = folder/'episodes.json'
        if report.is_file():
            evidence = read(report)
            if any(evidence[k] != v for k,v in details.items()):
                raise ValueError(f'Replay was created from different inputs at {folder}')
        else:
            param = pickle.loads(checkpoint.read_bytes()) if checkpoint else baseline
            env, run = build(shape, 'pure' if arm=='bc' else arm, zero)
            holds, outcomes, pieces = [], [], []
            for index in range(0, len(seeds), 8):
                keys = jax.vmap(jax.random.PRNGKey)(jp.asarray(seeds[index:index+8], jp.int32))
                trace = jax.device_get(run(param, keys))
                _, hold, success = summarize(trace, env.arm, env.residual_bound, env._lowers, env._uppers)
                if zero and trace['requested_residual'].any():
                    raise ValueError('The reference-only panel produced a correction')
                holds.extend(hold.tolist())
                outcomes.extend(success.tolist())
                pieces.append({key: trace[key] for key in TRACE_FIELDS})
            evidence = dict(details, hold_sec=holds, success30=outcomes)
            temporary = folder/'traces.tmp.npz'
            np.savez_compressed(temporary, **{k:np.concatenate([a[k] for a in pieces]) for k in TRACE_FIELDS})
            temporary.replace(folder/'traces.npz')
            save(report, evidence)
        with np.load(folder/'traces.npz', allow_pickle=False) as trace:
            success = check_trace(trace, evidence)
            qpos = trace['initial_qpos']
            np.testing.assert_array_equal(qpos, reset_states.setdefault(shape, qpos))
        rows.append(dict(evidence, count=int(success.sum())))
        print(root.name, shape, arm, seed, kind, step, int(success.sum()), len(success), flush=True)
    effects = []
    for new in rows:
        if new['arm'] != 'recovery':
            continue
        for old in rows:
            if (old['arm'] not in ARMS or
                    any(old[k] != new[k] for k in ('shape','seed','kind'))):
                continue
            a, b = map(np.asarray, (new['success30'], old['success30']))
            effects.append(dict(shape=new['shape'], seed=new['seed'], kind=new['kind'], control=old['arm'],
                                recovery_steps=new['steps'], control_steps=old['steps'],
                                recovery_count=new['count'], control_count=old['count'],
                                recovery_only=int((a & ~b).sum()), control_only=int((b & ~a).sum())))
    save(root/'comparison.json', dict(matched_reset_qpos=True, seeds=seeds, cases=rows, comparisons=effects))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--panel', required=True, choices=('R09', 'R10', 'R10_priors', 'R11'))
    args = parser.parse_args()
    mapped = args.fit/'recovery_reference.npz'
    fit = read(args.fit/'fit.json')
    expected = fit['methods']['recovery']['ref_sha256']
    if fit['task'] != 'early_cube' or fit['source_sha256'] != digest(SOURCE) or digest(mapped) != expected:
        raise ValueError('The three-shape reference must come from the fixed 36 mm cube fit')
    seeds = list(range(2000,2032))
    for panel in (('R10_priors', 'R10') if args.panel == 'R10' else (args.panel,)):
        jobs = make_jobs(args.output, panel)
        run = args.output/panel
        run.mkdir(parents=True, exist_ok=True)
        save(run/'protocol.json', dict(seeds=seeds, fit_sha256=digest(args.fit/'fit.json'),
                                       evaluator_sha256=digest(Path(__file__))), freeze=True)
        dispatch(jobs, run, mapped, seeds)


if __name__ == '__main__':
    main()
