"""Trace the S18 ball on its support before any wrist approach or finger closure."""

from argparse import ArgumentParser
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np

import s18_physics as physics
import s17_ball as ball
from run_s19_s18 import OUTPUT, write
from s17_ball import CENTER, DT, STAGES_SEC


CASES = ('soft_nominal', 'soft_stiffer', 'soft_low_friction')
SEEDS = (620100, 620101)


@contextmanager
def tray_fixture(halfspan_mm, rolling_resistance=False, contact_time_constant=None, pocket_depth_mm=None):
    if halfspan_mm is None and not rolling_resistance and contact_time_constant is None and pocket_depth_mm is None:
        yield
        return
    original_scene = ball.scene_xml

    def scene_with_tray_fixture(*args, **kwargs):
        root = ET.fromstring(original_scene(*args, **kwargs))
        geom = root.find(".//geom[@name='s17_tray_geom']")
        if halfspan_mm is not None:
            depth = geom.attrib['size'].split()[2]
            span = halfspan_mm/1000
            geom.set('size', f'{span:g} {span:g} {depth}')
        if pocket_depth_mm is not None:
            # Use one tray geom so the existing support and forbidden-contact checks still apply.
            span_x, span_y, thickness = map(float, geom.get('size').split())
            xs, ys = np.meshgrid(np.linspace(-span_x, span_x, 21), np.linspace(-span_y, span_y, 21))
            rim = np.clip((np.hypot(xs/span_x, ys/span_y)-.35)/.65, 0., 1.)
            depth = pocket_depth_mm/1000
            asset = root.find('asset')
            if asset is None:
                asset = ET.SubElement(root, 'asset')
            ET.SubElement(asset, 'hfield', name='s19_tray_pocket', nrow='21', ncol='21',
                          size=f'{span_x:g} {span_y:g} {depth:g} {2*thickness:g}',
                          elevation=ball.numbers(rim))
            geom.attrib.pop('size')
            geom.set('type','hfield')
            geom.set('hfield','s19_tray_pocket')
            geom.set('pos',f'0 0 {thickness:g}')
        if rolling_resistance:
            geom.set('condim', '6')
        if contact_time_constant is not None:
            geom.set('solref', f'{contact_time_constant:g} 1')
        return ET.tostring(root, encoding='unicode')

    with patch.object(ball, 'scene_xml', scene_with_tray_fixture):
        yield


def trace(name, seed, timestep, damping=None):
    material = {'timestep': timestep}
    if damping is not None:
        material['damping'] = damping
    with patch.dict(physics.MATERIAL['soft'], material):
        world = physics.World(name)
    sim = world.sim
    sim.approach.fill(0.)
    sim.scheduled_push = True
    sim.external_schedule.fill(0.)
    sim.reset(seed, jitter=.002, preload=world.preload)
    bounds = sim.model.geom_size[sim.tray_geom].tolist()
    anchor = sim.tray_home
    rows = []
    for _ in range(round(STAGES_SEC[2]/DT)):
        state = sim.step(sim.initial_ctrl, precise=True)
        rows.append(dict(time=state['time'], center_relative_to_tray_m=(state['center']-anchor).tolist(),
                         ball_center_z_offset_m=float(state['center'][2]-CENTER[2]),
                         tray_force_n=state['tray_force_n'], strain=state['strain'],
                         minimum_volume_ratio=state['min_volume'], numerical_ok=state['numerical_ok'],
                         alive=state['alive']))
        np.testing.assert_allclose(sim.data.mocap_pos[sim.hand], sim.home, rtol=0., atol=1e-12)
        if not state['alive']:
            break
    last = rows[-1]
    return dict(context=name, seed=seed, timestep_sec=timestep, tray_half_size_m=bounds,
                elastic_damping=physics.MATERIAL['soft']['damping'] if damping is None else damping,
                final=last, last_with_support=next((row for row in reversed(rows) if row['tray_force_n'] > 0), None),
                largest_lateral_offset_m=max(np.linalg.norm(row['center_relative_to_tray_m'][:2], ord=np.inf)
                                             for row in rows), trace=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--contexts', choices=CASES, nargs='+', default=CASES)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--timesteps', type=float, choices=(.001, .0005), nargs='+', default=(.001, .0005))
    parser.add_argument('--elastic-damping', type=float, nargs='+')
    parser.add_argument('--tray-pocket-depth-mm', type=float)
    args = parser.parse_args()
    if args.elastic_damping is not None:
        if args.output is None or any(not np.isfinite(value) or value < 0 for value in args.elastic_damping):
            parser.error('Specify an output and finite nonnegative damping values for a sweep')
    if args.tray_pocket_depth_mm is not None and (args.output is None or
            not 0 < args.tray_pocket_depth_mm < float('inf')):
        parser.error('Specify an output and a positive finite tray pocket depth')
    output = args.output or OUTPUT/'static_support_diagnostic.json'
    damping_values = args.elastic_damping or (None,)
    trials = []
    for name, seed, timestep, damping in product(args.contexts,args.seeds,args.timesteps,damping_values):
        with tray_fixture(None, pocket_depth_mm=args.tray_pocket_depth_mm):
            row = trace(name, seed, timestep, damping)
        trials.append(row)
        print(name, seed, timestep, row['elastic_damping'], row['final'], 'last supported', row['last_with_support'], flush=True)
    write(output, dict(complete=True, approach_disabled=True, tray_pocket_depth_mm=args.tray_pocket_depth_mm,
                      trials=trials))


if __name__ == '__main__':
    main()
