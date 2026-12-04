"""Measure cap-bottle clearance after release using a saved S11 pose."""

from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path

import mujoco
import numpy as np

from s19_cap_probe import RetargetedCap


def sweep(trace_path):
    sim = RetargetedCap('original')
    sim.reset(240000)
    with np.load(trace_path, allow_pickle=False) as trace:
        indices = np.flatnonzero(trace['released'])
        if not indices.size:
            raise ValueError('Trace contains no mechanically detached pose')
        index = indices[0]
        qpos, time = trace['qpos'][index], float(trace['time'][index])
    model, data = sim.model, sim.data
    data.eq_active[sim.thread_ids] = False
    sim.thread_mode()
    joints = {name: int(model.joint(f'cap_{name}').qposadr[0]) for name in ('lift', 'tilt_x', 'tilt_y', 'turn')}
    sim_axes = (0., -7., 7., -14., 14.)
    rows = []
    for tilt_x, tilt_y, extra_yaw in product(sim_axes, sim_axes, (0., -8., 8.)):
        path = []
        for distance in np.linspace(0., .045, 46):
            data.qpos[:] = qpos
            for joint, degrees in (('tilt_x', tilt_x), ('tilt_y', tilt_y), ('turn', extra_yaw)):
                data.qpos[joints[joint]] += np.deg2rad(degrees)
            data.qpos[joints['lift']] += distance
            mujoco.mj_forward(model, data)
            pairs = data.contact[:data.ncon].geom
            cap_bottle = ((sim.cap_mask[pairs[:, 0]] & sim.bottle_mask[pairs[:, 1]])
                          | (sim.bottle_mask[pairs[:, 0]] & sim.cap_mask[pairs[:, 1]]))
            depth = float(np.max(-data.contact[:data.ncon].dist[cap_bottle], initial=0.))
            path.append(depth)
        rows.append(dict(tilt_x_deg=tilt_x, tilt_y_deg=tilt_y, extra_yaw_deg=extra_yaw,
                         maximum_depth_m=max(path), depth_m=path))
    return dict(kind='kinematic-only clearance after physical detachment', trace=str(trace_path), time_s=time,
                insertion_steps_m=np.linspace(0., .045, 46).tolist(), paths=rows)


def lateral_sweep(trace_path, time_s):
    sim = RetargetedCap('original')
    sim.reset(240000)
    with np.load(trace_path, allow_pickle=False) as trace:
        choices = np.flatnonzero(trace['released'] & trace['paired'])
        if not choices.size:
            raise ValueError('Lateral clearance requires a physically held cap after release')
        index = choices[np.argmin(abs(trace['time'][choices]-time_s))]
        qpos, measured, lift = trace['qpos'][index], float(trace['time'][index]), float(trace['lift'][index])
    model, data = sim.model, sim.data
    data.qpos[:] = qpos
    data.eq_active[sim.thread_ids] = False
    sim.thread_mode()
    joints = {name: int(model.joint(f'cap_{name}').qposadr[0]) for name in ('x', 'y', 'turn', 'lift')}
    travel = np.linspace(0., max(0., .018-lift)+.004, 36)
    rows = []
    for x, y, yaw in product(np.linspace(-.004, .004, 9), np.linspace(-.004, .004, 9), (-12., 0., 12.)):
        levels, names = [], None
        for displacement in travel:
            factor = min(1., displacement/.004)
            data.qpos[:] = qpos
            for axis, amount in (('x', x*factor), ('y', y*factor), ('lift', displacement),
                                 ('turn', np.deg2rad(yaw)*factor)):
                data.qpos[joints[axis]] += amount
            mujoco.mj_kinematics(model, data)
            mujoco.mj_collision(model, data)
            contacts = data.contact[:data.ncon]
            a, b = contacts.geom.T
            indices = np.flatnonzero((sim.cap_mask[a] & sim.bottle_mask[b]) |
                                     (sim.bottle_mask[a] & sim.cap_mask[b]))
            depths = -contacts.dist[indices]
            levels.append(float(np.max(depths, initial=0.)))
            if indices.size and levels[-1] == max(levels):
                witness = indices[int(depths.argmax())]
                names = [model.geom(int(g)).name for g in contacts.geom[witness]]
        rows.append(dict(x_m=x, y_m=y, yaw_deg=yaw, max_depth_m=max(levels),
                         integrated_depth_m2=float(np.trapezoid(levels, travel)), depth_m=levels,
                         deepest_pair=names))
    straight = next(row for row in rows if row['x_m'] == row['y_m'] == row['yaw_deg'] == 0.)
    best = min(rows, key=lambda row: (row['max_depth_m'], row['integrated_depth_m2']))
    return dict(kind='geometric-only lateral clearance from a retained cap', trace=str(trace_path),
                time_s=measured, initial_lift_m=lift, lift_delta_m=travel.tolist(),
                straight=straight, best=best, paths=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lateral-from-sec', type=float)
    args = parser.parse_args()
    result = (sweep(args.trace) if args.lateral_from_sec is None
              else lateral_sweep(args.trace, args.lateral_from_sec))
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    if args.lateral_from_sec is None:
        best = min(result['paths'], key=lambda row: row['maximum_depth_m'])
        print('straight path', result['paths'][0]['maximum_depth_m'], 'best pose',
              {k: v for k, v in best.items() if k != 'depth_m'}, flush=True)
    else:
        print('straight path', result['straight']['max_depth_m'],
              'best pose', {k: v for k, v in result['best'].items() if k != 'depth_m'}, flush=True)


if __name__ == '__main__':
    main()
