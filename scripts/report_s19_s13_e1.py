"""Audit and compare the original and R1 S13 E1 development calibration grids."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from csv import DictReader
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from tempfile import NamedTemporaryFile


SUITE = Path(__file__).resolve().parents[1]/'artifacts/orca_benchmark_suite'
HISTORICAL = SUITE/'S13/E1'
MAPPED = SUITE/'S19/S13/E1'
FILES = {'noise': ('noise_calibration.csv', ('task', 'method', 'std'), 64),
         'disturbance': ('disturbance_calibration.csv', ('task', 'disturbance_id'), 56)}
EXTENSIONS = ('E1_push_extension', 'E1_push_extension2', 'E1_push_extension3', 'E1_push_extension4')
SEEDS = set(range(132000, 132004))
METRICS = ('episode_success', 'pre_event_valid', 'post_event_success', 'maintained', 'dropped')
POLICY_FIELDS = ('checkpoint_sha256', 'reference_sha256', 'mapping', 'fit_sha256')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def grouped_rows(folder, name, fields, expected, seeds=SEEDS):
    with (folder/name).open() as stream:
        rows = list(DictReader(stream))
    if len(rows) != expected or any(row['split'] != 'development' for row in rows):
        raise ValueError(f'Wrong S13 calibration population in {folder/name}')
    groups = defaultdict(dict)
    for row in rows:
        group = groups[tuple(row[field] for field in fields)]
        seed = int(row['eval_seed'])
        if seed in group or any(row[metric] not in ('True', 'False') for metric in METRICS):
            raise ValueError(f'Invalid S13 calibration row in {folder/name}')
        group[seed] = row
    if any(group.keys() != seeds for group in groups.values()):
        raise ValueError(f'S13 calibration seeds differ in {folder/name}')
    return groups


def identities(label, historical=HISTORICAL, mapped=MAPPED):
    task, method_or_condition, *_ = label
    applied = 'residual' if method_or_condition == 'nominal' else method_or_condition
    files = [path/f'{task}_{applied}_identity.json' for path in (historical, mapped)]
    original, mapped = map(read_json, files)
    model_settings = [{k: v for k, v in row.items() if k not in POLICY_FIELDS} for row in (original, mapped)]
    if model_settings[0] != model_settings[1]:
        raise ValueError(f'S13 physics or controller configuration changed for {label}')
    for key in ('checkpoint_sha256', 'reference_sha256'):
        if not original[key] or not mapped[key] or (applied == 'bc' and original[key] != mapped[key]):
            raise ValueError(f'S13 control source mismatch for {label}')
    return {'historical': digest(files[0]), 'rerun': digest(files[1])}


def outcome(original, mapped, field):
    before, after = ({seed for seed, row in group.items() if row[field] == 'True'}
                     for group in (original, mapped))
    return dict(historical=len(before), rerun=len(after), gained_seeds=sorted(after-before),
                lost_seeds=sorted(before-after))


def score_traces(folder, label, group):
    task, method_or_condition, *noise = label
    if noise:
        trace = f'{task}_{method_or_condition}_std{noise[0]}'
    elif method_or_condition == 'nominal':
        trace = f'{task}_residual_std0.0'
    else:
        trace = f'{task}_{method_or_condition}'
    results = Counter()
    for seed, metrics in group.items():
        path = folder/'traces'/f'{trace}_{seed}.csv'
        with path.open() as stream:
            rows = list(DictReader(stream))
        if not rows or len(rows) != int(metrics['eval_control_steps']):
            raise ValueError(f'Incomplete S13 calibration trace at {path}')
        hold = max(float(row['hold']) for row in rows)
        final = rows[-1]['valid'] == 'True'
        quality = all(row['forbidden'] == 'False' and float(row['penetration']) <= .003
                      for row in rows if float(row['time']) >= 3.)
        passed = hold >= 30 and final and quality
        if (passed != (metrics['episode_success'] == 'True') or hold != float(metrics['best_hold_sec'])):
            raise ValueError(f'S13 trace disagrees with the recorded score at {path}')
        applied = {int(row['step']): float(row['applied_push']) for row in rows if float(row['applied_push']) > 0}
        force_steps = {201, 202, 203, 204}
        if applied.keys() - force_steps or any(
                not isclose(force, float(metrics['push']), rel_tol=1e-6) for force in applied.values()):
            raise ValueError(f'S13 applied force differs from the registered condition at {path}')
        results.update(dict(passed=passed, hold_under_30_seconds=hold < 30,
                            final_frame_invalid=not final, release_quality_failure=not quality,
                            force_applied=bool(applied), full_force_window=applied.keys() == force_steps))
    return dict(results)


def compare_groups(historical, mapped, filename, fields, expected, seeds, labels=None):
    before, after = (grouped_rows(folder, filename, fields, expected, seeds) for folder in (historical, mapped))
    if before.keys() != after.keys() or (labels is not None and after.keys() != labels):
        raise ValueError(f'S13 grid conditions changed in {mapped/filename}')
    groups = [dict(
        zip(fields, label), identities_sha256=identities(label, historical, mapped),
        outcomes={metric: outcome(before[label], after[label], metric) for metric in METRICS},
        trace_checks={key: score_traces(folder, label, group[label]) for key, folder, group in
                      (('historical', historical, before), ('rerun', mapped, after))}
    ) for label in before]
    sources = {'historical': digest(historical/filename), 'rerun': digest(mapped/filename)}
    return groups, sources


def build():
    for path in (HISTORICAL, MAPPED):
        summary = read_json(path/'summary.json')
        split = read_json(path/'seed_split.json')
        calibration = set(split['calibration'])
        if (summary['status'] != 'grid_complete_not_protocol_selected'
                or (summary['noise_episodes'], summary['disturbance_episodes']) != (64, 56)
                or any(summary[key] for key in ('online_control_steps', 'ppo_updates', 'auxiliary_updates'))
                or not SEEDS <= calibration or (path == MAPPED and calibration != SEEDS)
                or split['held_out_executed']):
            raise ValueError(f'S13 grid is incomplete or contains online updates at {path}')
    commits = tuple((MAPPED/'episode_commits').glob('*.json'))
    if len(commits) != 112:
        raise ValueError('S13 grid must preserve all 112 physical episode commits')
    result = dict(scope='paired calibration seeds; development only', cases_per_group=len(SEEDS),
                  physical_episode_commits=len(commits), groups={}, sources={})
    for name, (filename, fields, expected) in FILES.items():
        result['groups'][name], result['sources'][name] = compare_groups(
            HISTORICAL, MAPPED, filename, fields, expected, SEEDS)
    return result


def build_extension(historical, mapped):
    grid = read_json(historical/'grid.json')
    if grid != read_json(mapped/'grid.json') or grid['push_window'] != [10., 10.2]:
        raise ValueError(f'S13 registered extension grid changed at {mapped}')
    seeds = set(grid['seeds'])
    conditions = [f'push_{value:g}' for value in grid['pushes']]
    conditions += [f'friction_{value:g}' for value in grid['frictions']]
    labels = {(task, condition) for task in grid['tasks'] for condition in conditions}
    expected = len(labels)*len(seeds)
    for path in (historical, mapped):
        summary = read_json(path/'summary.json')
        if summary['status'] != 'complete' or summary['episodes'] != expected:
            raise ValueError(f'S13 registered extension is incomplete at {path}')
    if len(tuple((mapped/'episode_commits').glob('*.json'))) != expected:
        raise ValueError(f'S13 extension episode commits are incomplete at {mapped}')
    filename, fields, _ = FILES['disturbance']
    groups, sources = compare_groups(historical, mapped, filename, fields, expected, seeds, labels)
    return dict(scope='paired calibration seeds; development only', grid=grid, cases_per_group=len(seeds),
                physical_episode_commits=expected, groups={'disturbance': groups},
                sources={'disturbance': sources})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--extension', choices=EXTENSIONS)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    folder = MAPPED if args.extension is None else MAPPED.with_name(args.extension)
    report = build() if args.extension is None else build_extension(HISTORICAL.with_name(args.extension), folder)
    output = args.output or folder/'paired_calibration.json'
    with NamedTemporaryFile(mode='w', dir=output.parent, prefix='.s13-e1-', delete=False) as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    Path(stream.name).replace(output)


if __name__ == '__main__':
    main()
