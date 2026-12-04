"""Test whether grip force and compliant wrist targets can prevent cap slip."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from s19_cap_probe import RetargetedCap, P05
from s11_cap import smooth


MODES = {
    'original': (0., None, 0.),
    'squeeze_1p5mm': (.0015, None, 0.),
    'squeeze_3mm': (.003, None, 0.),
    'squeeze_6mm': (.006, None, 0.),
    'squeeze_3mm_follow_8mm': (.003, .008, 0.),
    'squeeze_6mm_follow_8mm': (.006, .008, 0.),
    'squeeze_3mm_follow_yaw_positive': (.003, .008, 15.),
    'squeeze_3mm_follow_yaw_negative': (.003, .008, -15.),
}


class ExtractionCap(RetargetedCap):
    def __init__(self, mode, isolate_bottle_contact=False):
        super().__init__('original')
        self.isolate_bottle_contact = isolate_bottle_contact
        self.squeeze_m, self.slack_m, self.yaw_deg = MODES[mode]
        self.pads = [self.model.geom(name).id for name in
                     ('orca_thumb_tip_proxy_fit_02', 'orca_index_tip_proxy_fit_03')]
        self.dofs = self.model.jnt_dofadr[self.model.actuator_trnid[:, 0]]

    def thread_mode(self):
        engaged = super().thread_mode()
        if self.isolate_bottle_contact and not engaged:
            self.model.geom_conaffinity[self.cap_mask] = 1
            self.model.geom_conaffinity[self.bottle_mask] = 1
        return engaged

    def reset(self, seed):
        super().reset(seed)
        self.release_cap_center = None
        self.squeeze = np.zeros(self.model.nu)

    def grip_shift(self):
        center = self.data.xipos[self.cap]
        jac = np.zeros((3, self.model.nv))
        normals = []
        for pad in self.pads:
            delta = self.data.geom_xpos[pad]-center
            radial = delta-self.axis*(delta@self.axis)
            inward = -radial/max(np.linalg.norm(radial), 1e-8)
            mujoco.mj_jacGeom(self.model, self.data, jac, None, pad)
            normals.append(inward@jac[:, self.dofs])
        jacobian = np.asarray(normals)
        jacobian[:, 0] = 0.
        delta = jacobian.T@np.linalg.solve(jacobian@jacobian.T+3e-5*np.eye(len(self.pads)),
                                            np.full(len(self.pads), self.squeeze_m))
        return np.clip(delta, -.12, .12)

    def step(self):
        if self.released_at is not None and self.squeeze_m:
            if self.release_cap_center is None:
                self.release_cap_center = self.data.xipos[self.cap].copy()
                self.squeeze = self.grip_shift()
            elapsed = self.data.time-self.released_at
            self.ref_ctrl[-1] = np.clip(self.preload+smooth(elapsed/.35)*self.squeeze,
                                       *self.model.actuator_ctrlrange.T)
        return super().step()

    def target(self, time):
        position, rotation = super().target(time)
        if self.released_at is None or self.slack_m is None or self.release_cap_center is None:
            return position, rotation
        elapsed = time-self.released_at
        clearance = self.data.xipos[self.cap]-self.release_cap_center
        travel = max(0., float(clearance@self.axis))
        normal_lift = .05*smooth(elapsed/3.)
        actual_lift = min(normal_lift, travel+self.slack_m)
        lateral = clearance-float(clearance@self.axis)*self.axis
        lateral *= min(1., .004/max(np.linalg.norm(lateral), 1e-8))
        position += (actual_lift-normal_lift)*self.axis+lateral
        if self.yaw_deg:
            yaw = Rotation.from_rotvec(self.axis*np.deg2rad(self.yaw_deg)*smooth(elapsed/.8))
            pivot = self.center+self.axis*(self.pitch*self.frozen_angle+actual_lift)+lateral
            position, rotation = pivot+yaw.apply(position-pivot), yaw*rotation
        return position, rotation


def simulate(job):
    name, seed, isolate = job
    sim = ExtractionCap(name, isolate)
    sim.reset(seed)
    rows = []
    for _ in range(round(sim.duration/sim.dt)):
        row = sim.step()
        rows.append(row)
        if row['floor_contact'] or row['peak_force_n'] > 100:
            break
    trace = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    before = np.flatnonzero(trace['released'])
    first = int(before[0]) if before.size else len(rows)
    retained = np.flatnonzero(trace['released'] & trace['paired'])
    result = dict(mode=name, seed=seed, isolate_bottle_contact=isolate,
                  success=bool(rows[-1]['success']), released=bool(before.size),
                  release_step=first, release_time=sim.released_at, max_lift_m=float(trace['lift'].max()),
                  end_lift_m=rows[-1]['lift'], last_post_release_pair_sec=float(trace['time'][retained[-1]])
                  if retained.size else None, final_hold_sec=rows[-1]['hold_sec'],
                  best_hold_sec=sim.best_hold*sim.dt, peak_force_n=sim.max_force, depth_m=sim.max_depth,
                  grip_shift_rad=sim.squeeze.tolist(), bottle_contact_steps=int(trace['bottle_contact'][first:].sum()))
    return result, trace


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed-start', type=int, default=240000)
    p.add_argument('--count', type=int, default=2)
    p.add_argument('--workers', type=int, choices=(1, 2), default=2)
    p.add_argument('--modes', choices=tuple(MODES), nargs='+', default=list(MODES))
    p.add_argument('--isolate-bottle-contact', action='store_true', help='Diagnostic removal of cap-to-bottle contact after release')
    a = p.parse_args()
    if a.count <= 0 or a.modes[0] != 'original':
        p.error('Start with the original reference for paired state verification')
    a.output.mkdir(parents=True)
    seeds = range(a.seed_start, a.seed_start+a.count)
    (a.output/'protocol.json').write_text(json.dumps(dict(
        seeds=list(seeds), modes={k: MODES[k] for k in a.modes}, isolate_bottle_contact=a.isolate_bottle_contact,
        original_fit_sha256=sha256(P05.read_bytes()).hexdigest(), test_seconds=24), indent=2)+'\n')
    rows, baseline = [], {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        results = pool.map(simulate, product(a.modes, seeds, (a.isolate_bottle_contact,)))
        for row, trace in results:
            prefix = trace['qpos'][:row['release_step']+1]
            if row['mode'] == 'original':
                baseline[row['seed']] = prefix
            else:
                np.testing.assert_array_equal(prefix, baseline[row['seed']])
            np.savez_compressed(a.output/f"{row['mode']}_{row['seed']}.npz", **trace)
            rows.append(row)
            print(json.dumps(row), flush=True)
    (a.output/'episodes.json').write_text(json.dumps(rows, indent=2)+'\n')


if __name__ == '__main__':
    main()
