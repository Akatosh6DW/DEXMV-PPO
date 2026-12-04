"""Identify collision geometries in saved S03 poses after support withdrawal."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from run_s19_guidance_history import digest, read, save


DEFAULT_CONDITIONS = ('B0_nominal', 'B1_position', 'B2_yaw')
FIELDS = ('qpos', 'qvel', 'mocap', 'released', 'active', 'substep_penetration', 'push')
LIMIT_MM = 3.


def first_step(mask):
    steps = np.flatnonzero(mask)
    return int(steps[0]) if len(steps) else None


def snapshot_contacts(model, data, cube, trace, episode):
    released = trace['active'][episode] & (trace['released'][episode] > 0)
    penetration_mm = trace['substep_penetration'][episode].astype(float)*1000
    applied_push = np.any(trace['push'][episode] != 0, axis=-1)
    peaks, above_limit = {}, Counter()
    for step in np.flatnonzero(released):
        data.qpos[:] = trace['qpos'][episode, step]
        data.qvel[:] = trace['qvel'][episode, step]
        data.mocap_pos[:] = trace['mocap'][episode, step]
        mujoco.mj_forward(model, data)
        exceeded = set()
        for contact in data.contact[:data.ncon]:
            first, second = map(int, contact.geom)
            hand = second if first == cube else first if second == cube else -1
            if hand < 0 or model.geom_contype[hand] != 1:
                continue
            depth = -1000*float(contact.dist)
            name = model.geom(hand).name
            peaks[name] = max(peaks.get(name, 0.), depth)
            if depth > LIMIT_MM:
                exceeded.add(name)
        above_limit.update(exceeded)
    return dict(released_frames=int(released.sum()), peak_by_geometry_mm=peaks,
                over_limit_frames_by_geometry=dict(above_limit),
                first_applied_push_step=first_step(trace['active'][episode] & applied_push),
                first_released_over_limit_step=first_step(released & (penetration_mm > LIMIT_MM)),
                archived_substep_peak_mm=float(penetration_mm[released].max(initial=0.)))


def diagnose(replays, condition, budget):
    job_path = min((replays/'jobs').glob(f'{condition}_{budget}_*.json'))
    block = replays/job_path.stem
    config, summary = (read(block/name) for name in ('run_config.json', 'summary.json'))
    if summary['status'] != 'completed' or summary['job_sha256'] != digest(job_path):
        raise ValueError(f'The original replay was not committed: {block}')
    model_path = Path(config['model'])
    if digest(model_path) != config['model_sha256']:
        raise ValueError(f'The replay model changed: {model_path}')
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    cube = model.geom('cube').id
    preview = block/'evaluation/preview_trajectories.npz'
    with np.load(preview, allow_pickle=False) as saved:
        trace = {name: saved[name] for name in FIELDS}
    rows = read(block/'evaluation/episodes.json')[:len(trace['qpos'])]
    preview_count = len(trace['qpos'])
    if [row['seed'] for row in rows] != list(range(config['eval_start'], config['eval_start']+preview_count)):
        raise ValueError(f'Unexpected preview reset list: {preview}')
    cases = []
    for index, row in enumerate(rows):
        details = snapshot_contacts(model, data, cube, trace, index)
        if not np.isclose(details['archived_substep_peak_mm'], 1000*row['post_release_penetration_m'], atol=1e-5):
            raise ValueError(f'Preview penetration peak differs from episode {row["seed"]}')
        cases.append(dict(seed=row['seed'], strict_success=row['clean_success30'], **details))
    return dict(model_sha256=config['model_sha256'], checkpoint_sha256=config['checkpoint_sha256'],
                preview_sha256=digest(preview), cases=cases)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('replays', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--conditions', nargs='+', default=DEFAULT_CONDITIONS)
    parser.add_argument('--budget', type=int, choices=(163_840, 655_360), default=655_360)
    args = parser.parse_args()
    results = {condition: diagnose(args.replays, condition, args.budget) for condition in args.conditions}
    save(args.output, dict(scope='contact recomputation at saved control-rate poses', limit_mm=LIMIT_MM,
                           budget=args.budget, conditions=results))
    print('Verified contacts in saved S03 previews:', sum(len(row['cases']) for row in results.values()))


if __name__ == '__main__':
    main()
