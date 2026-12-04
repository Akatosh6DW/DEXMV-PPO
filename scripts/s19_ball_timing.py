"""Preserve the Orca ball scene while changing the video's finger contact timing."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np

from probe_s17_ball import load_plan
import s17_ball
from s17_ball import BallGrasp, CENTER, DT, END_SEC, FRICTION, MAX_STRAIN, STAGES_SEC, fraction, smooth
from s17_formal_control import SINGLE, grade
from train_s17_formal import PLAN


class TimedBallGrasp(BallGrasp):
    """Retarget closure by finger group within the original joint limits."""

    def __init__(self, plan, *, mapping=(0., 0., 0.), approach_lag=0., **physics):
        super().__init__(plan, **physics)
        self.delay, thumb, fingers = mapping
        self.thumb = np.array([self.model.actuator(index).name.startswith('right_t-')
                               for index in range(self.model.nu)])
        self.preload_shift = np.where(self.thumb, thumb, fingers)
        if approach_lag:
            microtime = np.arange(1, len(self.approach)+1)*self.model.opt.timestep
            self.approach = smooth(fraction(microtime, STAGES_SEC[0], STAGES_SEC[2]+approach_lag))

    def reference(self, time, *, linear=False):
        if self.delay == 0. and not self.preload_shift.any():
            return super().reference(time, linear=linear)
        by_finger = time - np.where(self.thumb, self.delay, 0.)
        progress = fraction(by_finger, STAGES_SEC[2], STAGES_SEC[3])
        progress = np.clip(progress, 0., 1.) if linear else smooth(progress)
        end = self.plan.ctrl_touch + (self.preload+self.preload_shift)*(self.plan.ctrl_press-self.plan.ctrl_touch)
        return np.clip(self.initial_ctrl+progress*(end-self.initial_ctrl), self.low, self.high)


def ball_with_tray(young, timestep, width, **mapping):
    original_xml = s17_ball.scene_xml

    def wider_tray(*args, **kwargs):
        root = ET.fromstring(original_xml(*args, **kwargs))
        tray = root.find(".//geom[@name='s17_tray_geom']")
        tray.set('size', f'{width:g} {width:g} .002')
        return ET.tostring(root, encoding='unicode')

    with patch.object(s17_ball, 'scene_xml', wider_tray):
        return TimedBallGrasp(load_plan(PLAN), timestep=timestep, young=young, damping=.00025,
                              friction=FRICTION*.94, **mapping)


def audit(job):
    young, timestep, delay, lag, width, push, seed = job
    sim = ball_with_tray(young, timestep, width, mapping=(delay, 0., 0.), approach_lag=lag,
                         aligned_single=True)
    sim.reset(seed, jitter=.002, preload=.25, push=push)
    rows = []
    for tick in range(round(END_SEC/DT)):
        row = sim.step(sim.reference((tick+1)*DT), precise=True)
        rows.append(row)
        if not row['alive']:
            break
    violations = [row for row in rows if row['strain'] > MAX_STRAIN]
    contact = next((row for row in rows if max(row['loads'].max(), row['forbidden_force_n']) > .02), None)
    first = violations[0] if violations else None
    scheduled = ((*SINGLE, sim.push),) if push else ()
    return dict(young=young, timestep=timestep, thumb_delay=delay, approach_lag=lag,
                tray_half_width_m=width, push_n=push, seed=seed, **grade(rows, scheduled),
                numerical_ok=rows[-1]['numerical_ok'], evaluated_controls=len(rows),
                peak_strain=max(row['strain'] for row in rows),
                best_hold_sec=max(row['best_hold_sec'] for row in rows),
                last_height_m=float(rows[-1]['center'][2]),
                first_loaded_hand_time=None if contact is None else contact['time'],
                first_overlimit=None if first is None else {
                    'time': first['time'], 'strain': first['strain'], 'min_volume': first['min_volume'],
                    'load_n': first['peak_force_n'], 'tray_force_n': first['tray_force_n'],
                    'forbidden_force_n': first['forbidden_force_n'],
                })


def audit_support(young, timestep, width):
    sim = ball_with_tray(young, timestep, width)
    sim.reset(895200, jitter=.002, preload=.25)
    sim.approach.fill(0.)
    sim.lift.fill(0.)
    sim.retract.fill(0.)
    rows = []
    for _ in range(round(3./DT)):
        row = sim.step(sim.initial_ctrl, precise=True)
        rows.append({k: row[k] for k in ('time', 'alive', 'numerical_ok', 'strain', 'min_volume',
                                        'tray_force_n', 'forbidden_force_n')})
        rows[-1]['center_error_m'] = (row['center']-CENTER).tolist()
        rows[-1]['finger_load_n'] = float(row['loads'].sum())
        if not row['alive']:
            break
    return dict(young=young, timestep=timestep, tray_half_width_m=float(sim.model.geom_size[sim.tray_geom, 0]),
                seed=895200, rows=rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--young', type=float, nargs='+', default=[10000., 12000.])
    parser.add_argument('--timestep', type=float, nargs='+', default=[.001, .0005, .00025])
    parser.add_argument('--thumb-delay', type=float, nargs='+', default=[0., -.30])
    parser.add_argument('--approach-lag', type=float, nargs='+', default=[0.])
    parser.add_argument('--support-only', action='store_true')
    parser.add_argument('--tray-half-width-mm', type=float, nargs='+', default=[18.])
    parser.add_argument('--seed-start', type=int, default=895200)
    parser.add_argument('--count', type=int, default=4)
    parser.add_argument('--push', type=float, nargs='+', default=[0.])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    widths = [mm/1000 for mm in args.tray_half_width_mm]
    if any(not np.isfinite(width) or width <= 0. for width in widths):
        parser.error('Tray widths must be finite and positive')
    if args.count <= 0 or any(not np.isfinite(force) or force < 0 for force in args.push):
        parser.error('Counts must be positive and force magnitudes finite and nonnegative')
    if args.support_only:
        rows = [audit_support(*values) for values in product(args.young, args.timestep, widths)]
        (args.output/'support.json').write_text(json.dumps(rows, indent=2)+'\n')
        for row in rows:
            print(row['young'], row['timestep'], row['tray_half_width_m'], row['rows'][-1], flush=True)
        return
    conditions = tuple(product(args.young, args.timestep, args.thumb_delay,
                               args.approach_lag, widths, args.push,
                               range(args.seed_start, args.seed_start+args.count)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(audit, conditions))
    if len(rows) != len(conditions):
        raise RuntimeError('Ball timing audit lost paired trials')
    (args.output/'trials.json').write_text(json.dumps(rows, indent=2)+'\n')
    for key in sorted({job[:6] for job in conditions}):
        group = [row for row in rows if (row['young'], row['timestep'], row['thumb_delay'],
                                         row['approach_lag'], row['tray_half_width_m'], row['push_n']) == key]
        print(*key, sum(row['delivery'] for row in group), sum(row['sustained'] for row in group),
              [row['first_overlimit']['time'] if row['first_overlimit'] else None for row in group], flush=True)


if __name__ == '__main__':
    main()
