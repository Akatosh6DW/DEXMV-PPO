"""Compare the registered S17 curriculum and open-start schedules under R1."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from report_orca_suite import bootstrap_interval
from report_s19_ball import checked_panel, committed_panels, digest, read_cases
from report_s19_cube import convergence
from run_s19_ball_matrix import REFERENCE, lock_output


ARMS = ('original', 'recovery')
SERIES = ('course', 'matched')
FINAL = 20_480
STAGE_OUTCOMES = ('lifted', 'strict_hold', 'delivery', 'full_quality', 'numerical_ok')


def nominal_endpoint(root, material, arm, series, repeat, phase, seeds):
    name = f'{arm}_{series}_s{repeat}_p{phase}'
    run = root/material/name
    heldout = root/material/f'heldout_{name}'
    if not (heldout/'complete.json').is_file():
        return None
    ref = REFERENCE/material/f'{series}_s{repeat}_p{phase}'
    old = json.loads((ref/'config.json').read_text())
    cfg = json.loads((run/'config.json').read_text())
    mapping = json.loads((run/'s19_mapping.json').read_text())
    if (cfg['method'] != 'residual' or cfg['incremental'] or cfg['parent'] is not None
            or any(cfg[k] != old[k] for k in ('material', 'course', 'seed', 'steps', 'interval', 'num_envs'))
            or mapping['mode'] != arm or digest(run/'model.xml') != digest(ref/'model.xml')):
        raise ValueError(f'Mapped course differs from its registered reset or schedule: {run}')
    if phase > 0:
        previous = root/material/f'{arm}_{series}_s{repeat}_p{phase-1}'/f'step_{FINAL:09d}'/'params.pkl'
        if Path(cfg['init']).resolve() != previous.resolve() or digest(previous) != mapping['init_sha256']:
            raise ValueError(f'Phase does not initialize from the previous budget: {run}')
    elif cfg['init'] is not None:
        raise ValueError(f'First phase inherited an unexpected checkpoint: {run}')
    protocol = json.loads((heldout/'protocol.json').read_text())
    proof = json.loads((heldout/'complete.json').read_text())
    steps = protocol['steps']
    if (protocol['seeds'] != seeds or protocol['conditions'] != ['nominal']
            or steps != [0, 10240, FINAL] or proof['episodes'] != len(steps)*len(seeds)
            or protocol['mapping'] != mapping):
        raise ValueError(f'Incomplete or different open-start evaluation: {heldout}')
    recorded, complete, _ = committed_panels(heldout, protocol)
    if not complete:
        raise ValueError(f'Open-start evaluation is incomplete at {heldout}')
    results = {}
    for step in steps:
        checkpoint = run/f'step_{step:09d}'/'params.pkl'
        if digest(checkpoint) != protocol['checkpoint_sha256'][str(step)]:
            raise ValueError(f'Changed weight in {run}')
        rows, _ = checked_panel(heldout, recorded[step, 'nominal'], seeds)
        results[step] = np.asarray([row['delivery'] for row in rows], dtype=float)
    return results


def archived_endpoint(material, series, repeat, phase, seeds, source):
    name = f'{series}_s{repeat}_p{phase}'
    location = REFERENCE/material
    episodes = location/'heldout'/name/'nominal/episodes.json'
    checkpoint = location/name/f'step_{FINAL:09d}'/'params.pkl'
    proof = source[f'{name}/nominal']
    if digest(episodes) != proof['episodes_sha256'] or digest(checkpoint) != proof['checkpoint_sha256']:
        raise ValueError(f'Archived course evidence changed: {name}')
    return read_cases(episodes, seeds)


def contrast(left, right, repeats):
    shared = [i for i in repeats if i in left and i in right]
    if not shared:
        return None
    a, b = (np.stack([items[r] for r in shared]) for items in (left, right))
    delta = a-b
    return dict(repeats=shared, cases_per_repeat=a.shape[1], difference=float(delta.mean()),
                crossed_bootstrap_95=bootstrap_interval(delta))


def cumulative_curves(phases):
    cumulative, boundaries = {}, []
    for phase in range(3):
        if phase not in phases:
            break
        trace = phases[phase]
        for step, scores in trace.items():
            budget = FINAL*phase+step
            if budget in cumulative:
                differences = int(np.count_nonzero(cumulative[budget] != scores))
                boundaries.append(dict(steps=budget, cases=len(scores), changed_cases=differences))
            else:
                cumulative[budget] = scores
    return cumulative, boundaries


def curve(cumulative):
    steps = np.asarray(sorted(cumulative))
    scores = np.asarray([cumulative[step].mean() for step in steps])
    return dict(successes={int(step): int(cumulative[step].sum()) for step in steps},
                convergence=convergence(steps, scores, .75))


def compatible_steps(steps, boundaries):
    mismatches = [edge['steps'] for edge in boundaries if edge['changed_cases']]
    return sorted(step for step in steps if not mismatches or step <= min(mismatches))


def report_curves(runs):
    reports = {}
    for repeat, phases in runs.items():
        values, boundaries = cumulative_curves(phases)
        steps = compatible_steps(values, boundaries)
        reports[repeat] = dict(curve=curve({step: values[step] for step in steps}) if len(steps) > 1 else None,
                               phase_boundaries=boundaries)
    return reports


def learning_comparison(left, right, repeats):
    comparisons = {}
    for repeat in repeats:
        a, a_boundaries = cumulative_curves(left.get(repeat, {}))
        b, b_boundaries = cumulative_curves(right.get(repeat, {}))
        shared = compatible_steps(a.keys() & b.keys(), a_boundaries+b_boundaries)
        if len(shared) < 2:
            continue
        lhs, rhs = (curve({step: arm[step] for step in shared}) for arm in (a, b))
        lconv, rconv = lhs['convergence'], rhs['convergence']
        diff_auc = lconv['auc']-rconv['auc']
        lgate, rgate = (row['first_confirmed_step'] for row in (lconv, rconv))
        comparisons[repeat] = dict(shared_budget=shared[-1], left=lhs, right=rhs,
                                   area_difference=diff_auc, area_difference_above_initial=diff_auc-(lconv['first']-rconv['first']),
                                   confirmed_step_difference=lgate-rgate if lgate is not None and rgate is not None else None)
    return comparisons


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with lock_output(args.output.resolve()):
        report_curriculum(args)


def report_curriculum(args):
    seeds = json.loads((REFERENCE/'protocol.json').read_text())['heldout']
    sources = json.loads((REFERENCE/'analysis/results.json').read_text())['sources']
    repeats = (0, 1, 2)
    materials, learning = {}, {}
    missing = []
    for material in ('rigid', 'soft'):
        results = []
        trajectories = {(arm, series): {} for arm in ARMS for series in SERIES}
        for phase in range(3):
            points = {}
            archived_outcomes = {}
            for series in SERIES:
                episodes = {r: archived_endpoint(material, series, r, phase, seeds, sources[material])
                            for r in repeats}
                points['archived_incremental_ppo', series] = {
                    r: {FINAL: np.asarray([row['delivery'] for row in rows], dtype=float)}
                    for r, rows in episodes.items()}
                archived_outcomes[series] = {
                    r: {outcome: sum(row[outcome] for row in rows) for outcome in STAGE_OUTCOMES}
                    for r, rows in episodes.items()}
                for arm in ARMS:
                    points[arm, series] = {}
                    for repeat in repeats:
                        result = nominal_endpoint(args.root, material, arm, series, repeat, phase, seeds)
                        if result is None:
                            missing.append(dict(material=material, arm=arm, series=series,
                                                repeat=repeat, phase=phase))
                        else:
                            points[arm, series][repeat] = result
                            trajectories[arm, series].setdefault(repeat, {})[phase] = result
            endpoints = {key: {r: curve[FINAL] for r, curve in runs.items()} for key, runs in points.items()}
            results.append(dict(phase=phase, cumulative_steps=FINAL*(phase+1),
                archived_stage_outcomes=archived_outcomes,
                counts={f'{arm}/{series}': {r: {step: int(values.sum()) for step, values in c.items()}
                                          for r, c in curves.items()}
                        for (arm, series), curves in points.items()},
                course_minus_open={arm: contrast(endpoints[arm, 'course'], endpoints[arm, 'matched'], repeats)
                                   for arm in ('archived_incremental_ppo', *ARMS)},
                r1_minus_original={series: contrast(endpoints['recovery', series], endpoints['original', series],
                                                    repeats) for series in SERIES}))
        materials[material] = results
        learning[material] = dict(
            arms={f'{arm}/{series}': report_curves(runs) for (arm, series), runs in trajectories.items()},
            r1_minus_original={series: learning_comparison(trajectories['recovery', series],
                                                            trajectories['original', series], repeats) for series in SERIES},
            course_minus_open={arm: learning_comparison(trajectories[arm, 'course'],
                                                        trajectories[arm, 'matched'], repeats) for arm in ARMS})
    report = dict(metric='full_delivery_on_registered_open_start', cases_per_repeat=len(seeds),
                  completed_mapped_schedule=not missing, missing=missing, materials=materials,
                  threshold=.75, learning=learning)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2)+'\n')
    temporary.replace(args.output)
    print('Mapped schedule panels left:', len(missing), flush=True)


if __name__ == '__main__':
    main()
