"""Pair the archived soft-ball physics pilots with the fixed S19 ball reference."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from fcntl import LOCK_EX, flock
from itertools import groupby
from pathlib import Path

import numpy as np

from probe_s17_ball import load_plan, replay
from run_s19_ball_matrix import DEFAULT_FIT, REFERENCE
from run_s19_early_cube import wait_for_memory
from run_s19_guidance_history import digest, read, save
from s17_ball import BallGrasp, MASS, MAX_FORCE, MAX_PENETRATION, MAX_STRAIN
from s19_ball_worker import make_sim


ARCHIVE = REFERENCE.parent/'development'
SOURCE = REFERENCE.parent/'inputs/grasp_plan.json'
OUTPUT = REFERENCE.parents[1]/'S19/ball/S17_reference_pilots'
FOLDERS = ('soft_push_boundary', 'soft_material_screen', 'soft_stiffness_pilot', 'soft_dynamics_confirm',
           'soft_preload', 'soft_preload_confirmation')
SUITES = {name: f'{name}/episodes.json' for name in FOLDERS}
SUITES.update(soft_damping_opening='soft_damping_opening.json', soft_wrist_height='soft_wrist_height.json')
FIELDS = ('young', 'timestep', 'damping', 'opening', 'height_mm', 'jitter', 'push', 'preload')


def configuration(name, row):
    if name == 'soft_damping_opening':
        young, timestep, damping, opening = row['spec']
        return dict(young=young, timestep=timestep, damping=damping, opening=opening, height_mm=0.,
                    jitter=.002, push=0., preload=.5, seed=5100)
    return dict(young=row.get('young_pa', 10000.), timestep=row.get('timestep_sec', .001),
                damping=row.get('damping', .00025 if name == 'soft_wrist_height' else .002),
                opening=1., height_mm=row.get('height_mm',0.), jitter=row['jitter_m'], push=row['push_n'],
                preload=row['preload'], seed=row['seed'])


def archived_plan(fit):
    video = read(fit)
    if video['source_sha256'] != digest(SOURCE) or video['version'] != 'S19-ball-map-1':
        raise ValueError('Soft-ball pilots require the original S17 video reference')
    mappings = {name:video['methods'][name]['mapping']['soft_s17'] for name in ('original', 'recovery')}
    archives = {name:read(ARCHIVE/file) for name,file in SUITES.items()}
    settings = {name:[configuration(name,row) for row in rows] for name,rows in archives.items()}
    if sum(map(len, settings.values())) != 320 or any(
            len({tuple(case.values()) for case in cases}) != len(cases) for cases in settings.values()):
        raise ValueError('Missing or duplicate original S17 soft-ball cases')
    plan = dict(source_sha256=digest(SOURCE), fit_sha256=digest(fit), mappings=mappings,
                source_case_hashes={name:digest(ARCHIVE/file) for name,file in SUITES.items()}, settings=settings)
    return plan, archives


def physics(geometry, job, mapping, recorded):
    if 'plan' in recorded:
        values = asdict(geometry)
        values['relative_center'] = np.asarray(recorded['plan']['relative_center'])
        for key,value in values.items():
            np.testing.assert_array_equal(value, recorded['plan'][key])
        geometry = replace(geometry, relative_center=values['relative_center'])
    if job['opening'] != 1.:
        rigid = BallGrasp(geometry)
        opened = geometry.ctrl_touch+job['opening']*(geometry.ctrl_open-geometry.ctrl_touch)
        geometry = replace(geometry, ctrl_open=np.clip(opened,rigid.low,rigid.high))
    sim = make_sim(geometry, {key:job[key] for key in ('young','timestep','damping')}, mapping)
    if not np.isclose(sum(sim.model.body_mass[sim.model.flex_vertbodyid]), MASS):
        raise ValueError('The original soft-ball mass changed')
    try:
        result, _ = replay(sim, job['seed'], **{k:job[k] for k in ('jitter','push','preload')})
    except (FloatingPointError, RuntimeError) as error:
        if 'spec' not in recorded:
            raise
        return dict(seed=job['seed'], success=False, numerical_ok=False, peak_strain=None, error=str(error))
    return {k:v.tolist() if isinstance(v, (np.ndarray, np.generic)) else v for k,v in result.items()}


def quality(row):
    return (row['success'] and row['peak_force_n'] <= MAX_FORCE
            and row['peak_penetration_m'] <= MAX_PENETRATION and row['peak_strain'] <= MAX_STRAIN)


def paired_counts(rows, metric):
    pairs = [(metric(row['results']['original']),metric(row['results']['recovery'])) for row in rows]
    return dict(recovery_only=sum(b and not a for a,b in pairs),
                original_only=sum(a and not b for a,b in pairs))


def report(rows):
    def group(row):
        return tuple(row['settings'][key] for key in FIELDS)

    aggregates = []
    for key, members in groupby(sorted(rows, key=group), group):
        group_rows = list(members)
        result = {}
        for mode in ('original', 'recovery'):
            episodes = [row['results'][mode] for row in group_rows]
            strain = [episode['peak_strain'] for episode in episodes if episode['peak_strain'] is not None
                      and np.isfinite(episode['peak_strain'])]
            result[mode] = dict(success=sum(episode['success'] for episode in episodes),
                                full_quality=sum(quality(episode) for episode in episodes),
                                numerical_failures=sum(not episode['numerical_ok'] for episode in episodes),
                                mean_peak_strain=float(np.mean(strain)) if strain else None)
        pairs = dict(success=paired_counts(group_rows,lambda episode:episode['success']),
                     full_quality=paired_counts(group_rows,quality))
        aggregates.append(dict(settings=dict(zip(FIELDS,key,strict=True)), cases=len(group_rows),
                               results=result, paired=pairs))
    return aggregates


def verify_case(path, job, previous, plan):
    row = read(path)
    results = row['results']
    if (row['settings'] != job or row['fit_sha256'] != plan['fit_sha256']
            or set(results) != plan['mappings'].keys()
            or any(result['seed'] != job['seed'] for result in results.values())
            or row['original_outcome_reproduced'] != (results['original']['success'] == previous['success'])):
        raise ValueError(f'Soft-ball pilot case differs from the frozen plan or archive at {path}')
    return row


def suite_summary(rows):
    return dict(cases=len(rows), groups=report(rows),
                original_outcomes_reproduced=sum(row['original_outcome_reproduced'] for row in rows))


def verify_progress(plan, archive):
    progress = {}
    for name in SUITES:
        root = OUTPUT/name
        summary = root/'summary.json'
        published = read(summary) if summary.is_file() else None
        committed = set(root.glob('case_*.json'))
        rows = []
        for index, (job, previous) in enumerate(zip(plan['settings'][name], archive[name], strict=True)):
            path = root/f'case_{index:04d}.json'
            if path in committed:
                rows.append(verify_case(path, job, previous, plan))
                committed.remove(path)
        if committed:
            raise ValueError(f'Unexpected soft-ball pilot outputs in {root}: {sorted(committed)}')
        data = suite_summary(rows)
        expected = len(archive[name])
        if published is not None and (len(rows) != expected or published != data):
            raise ValueError(f'Soft-ball pilot summary differs from the committed cases at {summary}')
        progress[name] = dict(expected=expected, complete=published is not None, **data)
    return progress


def run_suite(root, name, plan, archive, minimum_memory):
    geometry = load_plan(SOURCE)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    with (root/'.lock').open('a') as lock:
        flock(lock, LOCK_EX)
        for index, (job, previous) in enumerate(zip(plan['settings'][name], archive, strict=True)):
            path = root/f'case_{index:04d}.json'
            if path.is_file():
                row = verify_case(path, job, previous, plan)
            else:
                wait_for_memory(minimum_memory, 'S17 soft-ball pilot')
                results = {mode:physics(geometry,job,mapping,previous)
                           for mode,mapping in plan['mappings'].items()}
                row = dict(settings=job, results=results, fit_sha256=plan['fit_sha256'],
                           original_outcome_reproduced=results['original']['success']==previous['success'])
                save(path, row, freeze=True)
            rows.append(row)
        save(root/'summary.json', suite_summary(rows))
    print(name, len(rows), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, default=DEFAULT_FIT)
    parser.add_argument('--suites', choices=tuple(SUITES), nargs='+', default=list(SUITES))
    parser.add_argument('--minimum-memory-kib', type=int, default=5_700_000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audit-only', action='store_true')
    mode.add_argument('--progress', action='store_true', help='verify results from all archived suites')
    args = parser.parse_args()
    if args.minimum_memory_kib <= 0 or len(set(args.suites)) != len(args.suites):
        parser.error('Use a positive memory threshold and distinct pilot suites')
    plan, archive = archived_plan(args.fit)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save(OUTPUT/'protocol.json', plan, freeze=True)
    if args.audit_only:
        print({name:len(plan['settings'][name]) for name in args.suites}, flush=True)
        return
    if args.progress:
        progress = verify_progress(plan, archive)
        save(OUTPUT/'verified_progress.json', progress)
        print({name: f'{row["cases"]}/{row["expected"]}' for name, row in progress.items()}, flush=True)
        return
    for suite in args.suites:
        run_suite(OUTPUT/suite, suite, plan, archive[suite], args.minimum_memory_kib)


if __name__ == '__main__':
    main()
