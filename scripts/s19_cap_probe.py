"""Replay S11 with bounded post-release changes to the video grasp and lift."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from s11_cap import CapPilot, OUT, smooth


P05 = OUT/'P05_contact_preload/fit.json'
BASE_MODES = ('original', 'settle', 'preload', 'tilt_positive', 'tilt_negative', 'postrelease_yaw')
FOLLOW_SLACK = {'follow_1mm': .001, 'follow_2mm': .002, 'follow_4mm': .004}
MODES = (*BASE_MODES, *FOLLOW_SLACK)


class RetargetedCap(CapPilot):
    def __init__(self, mode):
        fitted = json.loads(P05.read_text())
        super().__init__(moving=True, root_offset=fitted['root_offset_m'])
        original = np.asarray(self.meta['initial_ctrl'])
        posed = np.asarray(fitted['ctrl'])
        self.variation = mode
        self.shift = np.clip(.5*(posed-original), -.08, .08)
        self.preload = np.clip(2*posed-original, *self.model.actuator_ctrlrange.T)
        self.meta['initial_ctrl'] = posed.tolist()
        self.ref_time = np.array([0., 2.])
        self.ref_ctrl = np.stack([posed, self.preload])
        self.grip_time = 2.

    def reset(self, seed):
        super().reset(seed)
        self._cap_height_at_release = None

    def target(self, time):
        position, rotation = super().target(time)
        if self.released_at is None or self.variation in ('original', 'preload'):
            return position, rotation
        elapsed = time-self.released_at
        normal_lift = .05*smooth(elapsed/3.)
        if self.variation in FOLLOW_SLACK:
            height = float((self.data.xipos[self.cap]-self.center)@self.axis)
            if self._cap_height_at_release is None:
                self._cap_height_at_release = height
            travel = max(0., height-self._cap_height_at_release)
            limited = min(normal_lift, travel+FOLLOW_SLACK[self.variation])
            return position+(limited-normal_lift)*self.axis, rotation
        if self.variation == 'postrelease_yaw':
            spin = Rotation.from_rotvec(self.axis*np.deg2rad(8.)*smooth(elapsed/.35))
            pivot = self.center + self.axis*(self.pitch*self.frozen_angle+normal_lift)
            return pivot+spin.apply(position-pivot), spin*rotation
        delayed_lift = .05*smooth((elapsed-.35)/3.)
        position = position+(delayed_lift-normal_lift)*self.axis
        if self.variation == 'settle':
            return position, rotation
        # Compensate the wrist so the cap region is the center of the tilt.
        # All target changes are through the hand weld and joint actuators.
        radial = self.home_pos-self.center
        radial -= (radial@self.axis)*self.axis
        transverse = np.cross(self.axis, radial)
        transverse /= max(np.linalg.norm(transverse), 1e-8)
        sign = 1. if self.variation == 'tilt_positive' else -1.
        angle = sign*np.deg2rad(7.)*smooth(elapsed/.35)*(1-smooth((elapsed-1.1)/1.4))
        change = Rotation.from_rotvec(transverse*angle)
        pivot = self.center + self.axis*(self.pitch*self.frozen_angle+delayed_lift)
        return pivot+change.apply(position-pivot), change*rotation

    def step(self):
        if self.variation == 'preload' and self.released_at is not None:
            scale = smooth((self.data.time-self.released_at)/.35)
            self.ref_ctrl[-1] = np.clip(self.preload+scale*self.shift,*self.model.actuator_ctrlrange.T)
        return super().step()


def run(job):
    mode, seed = job
    sim = RetargetedCap(mode)
    sim.reset(seed)
    rows = []
    for _ in range(round(sim.duration/sim.dt)):
        row = sim.step()
        rows.append(row)
        if row['floor_contact'] or row['peak_force_n'] > 100:
            break
    record = dict(mode=mode, seed=seed, success=rows[-1]['success'], released=rows[-1]['released'],
                  release_time=sim.released_at, max_lift_m=max(row['lift'] for row in rows),
                  final_lift_m=rows[-1]['lift'], hold_sec=rows[-1]['hold_sec'],
                  best_hold_sec=sim.best_hold*sim.dt, initial_depth_m=sim.initial_depth,
                  max_depth_m=sim.max_depth, peak_force_n=sim.max_force,
                  bottleneck_bottle_contacts=sum(row['bottle_contact'] for row in rows if row['released']))
    return record, {name: np.asarray([row[name] for row in rows]) for name in rows[0]}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed-start', type=int, default=240000)
    parser.add_argument('--count', type=int, default=2)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--modes', choices=MODES, nargs='+', default=list(BASE_MODES))
    args = parser.parse_args()
    if min(args.count, args.workers) < 1:
        parser.error('Use positive worker and reset counts')
    args.output.mkdir(parents=True, exist_ok=False)
    episodes = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row, trace in pool.map(run, product(args.modes, range(args.seed_start, args.seed_start+args.count))):
            episodes.append(row)
            np.savez_compressed(args.output/f"{row['mode']}_{row['seed']}.npz", **trace)
            print(json.dumps(row), flush=True)
    (args.output/'episodes.json').write_text(json.dumps(episodes, indent=2)+'\n')


if __name__ == '__main__':
    main()
