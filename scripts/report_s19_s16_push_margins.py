"""Compare S16 curriculum and open-start recovery policies beyond binary push success."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from report_orca_suite import bootstrap_interval


CONDITION = 'push960'
ARM = 'recovery'
SCHEDULES = ('curriculum', 'open')
METRICS = ('pad_hold_sec', 'min_released_height_margin_mm', 'final_height_margin_mm', 'peak_force_n',
           'recovery_delay_sec')
SUITE = Path(__file__).resolve().parents[1]/'artifacts/orca_benchmark_suite'
DIRECTORY = SUITE/'S19/S15/S16_repeats/open_holdout'
PROTOCOL = SUITE/'S15/F01_registered/protocol.json'


def schedule_points(verified, schedule, seeds, initial):
    steps, episodes, bindings = [], [], []
    label = f'{ARM}/{schedule}'
    for point in verified['panels']:
        phase, step = point['phase'], point['stage_step']
        if point['condition'] != CONDITION or (phase > 1 and step == 0):
            continue
        evidence = point['arms'][label]
        original_schedule = evidence.get('source_series', schedule)
        original_phase = evidence.get('source_phase', phase)
        original_step = evidence.get('source_step', step)
        path = DIRECTORY/ARM/original_schedule/f'p{original_phase}'/CONDITION/f'step_{original_step:09d}'/'episodes.json'
        payload = path.read_bytes()
        fingerprint = sha256(payload).hexdigest()
        if fingerprint != evidence['episodes_sha256']:
            raise ValueError(f'S16 result differs from its authenticated replay report: {path}')
        data = json.loads(payload)
        rows = data['episodes']
        if (data['initial_qpos'] != initial or [row['seed'] for row in rows] != seeds
                or sum(row['clean_sustained_post_event_success'] for row in rows) != evidence['success']):
            raise ValueError(f'S16 result differs from its paired test population: {path}')
        steps.append(point['cumulative_steps'])
        episodes.append(rows)
        bindings.append(fingerprint)
    if steps != verified['continuous_hold_curves'][f'{label}/{CONDITION}']['steps']:
        raise ValueError(f'Missing audited checkpoints for {label}')
    return steps, episodes, bindings


def summarize_metric(values, steps):
    left, right = (values[schedule] for schedule in SCHEDULES)
    common = np.isfinite(left).all(axis=0) & np.isfinite(right).all(axis=0)
    if not common.any():
        return dict(complete_case_count=0)
    scores = {schedule: table[:, common] for schedule, table in values.items()}
    delta = scores[SCHEDULES[0]]-scores[SCHEDULES[1]]
    area = np.trapezoid(delta, steps, axis=0)/steps[-1]

    def estimate(rows):
        return dict(mean=float(rows.mean()), case_bootstrap_95=bootstrap_interval(rows[None]))

    return dict(complete_case_count=int(common.sum()),
                mean_by_schedule={schedule: table.mean(axis=1).tolist() for schedule, table in scores.items()},
                initial=estimate(delta[0]), terminal=estimate(delta[-1]), area=estimate(area),
                area_above_initial=estimate(area-delta[0]), terminal_gain_above_initial=estimate(delta[-1]-delta[0]))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    protocol = PROTOCOL.read_bytes()
    protocol_hash = sha256(protocol).hexdigest()
    seeds = json.loads(protocol)['heldout_seeds']
    verified = json.loads((DIRECTORY/'verified_progress.json').read_text())
    if verified['protocol_sha256'] != protocol_hash or verified['seeds'] != seeds:
        raise ValueError('S16 verified report does not match the original protocol')
    initial = json.loads((DIRECTORY/f'{CONDITION}_initial_qpos.json').read_text())
    schedules = {name: schedule_points(verified, name, seeds, initial) for name in SCHEDULES}
    steps = schedules[SCHEDULES[0]][0]
    if any(points[0] != steps for points in schedules.values()):
        raise ValueError('S16 paired push schedules must have the same cumulative budget')
    scores = {name: dict(
        strict=[sum(r['clean_sustained_post_event_success'] for r in rows) for rows in episodes],
        continuous_30s=[sum(r['success30'] for r in rows) for rows in episodes],
        maintained=[sum(r['maintained'] for r in rows) for rows in episodes],
        recovered=[sum(r['recovered'] for r in rows) for rows in episodes])
        for name, (_, episodes, _) in schedules.items()}
    diagnostics = {key: summarize_metric(
        {name: np.asarray([[row[key] for row in rows] for rows in episodes], dtype=float)
         for name, (_, episodes, _) in schedules.items()}, steps) for key in METRICS}
    result = dict(protocol_sha256=protocol_hash, condition=CONDITION, arm=ARM, test_seeds=seeds,
                  steps=steps, schedule_difference=list(SCHEDULES), scores=scores, diagnostics=diagnostics,
                  ordered_episode_sha256={name: data[2] for name, data in schedules.items()})
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2)+'\n')
    temporary.replace(args.output)


if __name__ == '__main__':
    main()
