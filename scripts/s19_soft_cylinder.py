"""Collect paired S12 deformable-cylinder retargeting and recovery labels."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from s12_soft import REFERENCE, SoftConfig, SoftGrasp
from s18_physics import actuator_axes
from s19_pose_retarget import LIMITS, OPTIONS, ROOT, variant


TIME = 10.
CFG = SoftConfig(timestep=.0002, hand_offset_z=.003)
_SIM = None


def native_sim():
    global _SIM
    if _SIM is None:
        _SIM = SoftGrasp(CFG)
    return _SIM


def velocity_kick(sim, impulse):
    model, data = sim.model, sim.data
    bodies = np.unique(model.flex_vertbodyid)
    if (bodies == 0).any() or not np.isclose(model.body_mass[bodies].sum(), CFG.mass):
        raise ValueError('Elastic vertex masses do not match the expected free flex volume')
    for body in bodies:
        start = model.body_jntadr[body]
        joints = np.arange(start, start+model.body_jntnum[body])
        if len(joints) != 3 or not np.all(model.jnt_type[joints] == mujoco.mjtJoint.mjJNT_SLIDE):
            raise ValueError('S12 impulse requires three slide axes at each free vertex')
        axes = model.jnt_axis[joints] @ data.xmat[body].reshape(3, 3).T
        data.qvel[model.jnt_dofadr[joints]] += axes @ impulse/CFG.mass
    mujoco.mj_forward(model, data)


def run_case(job):
    seed, candidate, reference, magnitude = job
    sim = native_sim()
    sim.reset(seed, jitter=.002)
    pulse_tick = round(TIME/CFG.control_dt)

    def advance(control):
        try:
            return sim.step(control)
        except (FloatingPointError, mujoco.FatalError):
            return dict(alive=False, valid=False, success15=False, numerical=False)

    prefix = []
    for control in reference[:pulse_tick]:
        prefix.append(advance(control))
        if not prefix[-1]['alive']:
            break
    ready = len(prefix) == pulse_tick and all(row['valid'] for row in prefix[-4:])
    backup = copy(sim.data)
    state = (sim.hold, sim.best, sim.max_strain, sim.max_depth, sim.peak_force, sim.ever_invalid)
    anchor = sim.vertices.mean(axis=0)
    theta = np.random.default_rng(seed+4711).uniform(0., 2*np.pi)
    impulse = magnitude*np.array([np.cos(theta), np.sin(theta), 0.])
    if ready:
        pads = [sim.model.geom(f'orca_{finger}_tip_proxy_fit_02').id for finger in
                ('thumb','index','middle','ring')]
        thumb = np.array([sim.model.actuator(i).name.startswith('right_t-') for i in range(sim.model.nu)])
        axes = actuator_axes(sim.model, sim.data, sim.dqids, pads, reference[-1]-reference[0], thumb)

    def finish(pushed, cap):
        sim.data = copy(backup)
        (sim.hold, sim.best, sim.max_strain, sim.max_depth, sim.peak_force, sim.ever_invalid) = state
        if len(prefix) != pulse_tick or not prefix[-1]['alive']:
            return dict(success=False, recovered=False, controls=0, applied=False,
                        numerical_ok=prefix[-1].get('numerical', True), peak_strain=float(sim.max_strain))
        if pushed:
            velocity_kick(sim, impulse)
        rows = []
        previous = anchor.copy()
        for control in reference[pulse_tick:]:
            if cap:
                center = sim.vertices.mean(0)
                slip = center-previous
                drift = center-anchor
                pressure = np.clip(np.linalg.norm(drift[:2])/.009 + np.linalg.norm(slip[:2])/.006, 0., 1.)
                strain = rows[-1]['max_principal_strain'] if rows else prefix[-1]['max_principal_strain']
                pressure -= max(0., strain-.20)*5
                lateral = np.clip(drift[:2]/.012 + slip[:2]/.007, -1., 1.)
                control = control + np.clip(.08*(axes @ np.r_[pressure, 0., lateral]), -cap, cap)
                previous = center
            rows.append(advance(control))
            if not rows[-1]['alive']:
                break
        full = len(rows)+pulse_tick == len(reference) and rows[-1]['alive']
        recovered = pushed and full and not sim.ever_invalid and all(row['valid'] for row in rows[20:])
        return dict(success=bool(full and rows[-1]['success15']), recovered=bool(recovered), controls=len(rows),
                    applied=pushed, numerical_ok=rows[-1].get('numerical', True), peak_strain=float(sim.max_strain))

    nominal = finish(False, 0.)
    trials = [dict(cap=cap, **finish(True, cap)) for cap in LIMITS] if ready else []
    viable = [item['cap'] for item in trials if item['recovered']]
    return dict(seed=seed, source_index=0, candidate=candidate, nominal=nominal['success'], ready=ready,
                nominal_physics=nominal, impulse_ns=impulse.tolist(), trials=trials,
                minimum_successful_tested_cap_rad=min(viable) if viable else None,
                controls=len(prefix)+nominal['controls']+sum(item['controls'] for item in trials))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed-start', type=int, required=True)
    parser.add_argument('--count', type=int, default=4)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--candidates', type=int, choices=range(len(OPTIONS)), nargs='+', default=list(range(len(OPTIONS))))
    parser.add_argument('--impulse', type=float, default=.006)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.workers, args.count) < 1 or not np.isfinite(args.impulse) or args.impulse <= 0:
        parser.error('Worker counts, reset counts and impulse must be positive')
    sim = native_sim()
    times = np.arange(1, round(CFG.episode_sec/CFG.control_dt)+1)*CFG.control_dt
    origin = np.stack([sim.reference(time) for time in times]).astype(np.float32)
    bank = np.stack([variant(origin, sim.model, c, CFG.approach_sec) for c in range(len(OPTIONS))])
    seeds = list(range(args.seed_start, args.seed_start+args.count))
    jobs = [(seed, c, bank[c], args.impulse) for c, seed in product(args.candidates, seeds)]
    labels_path = args.output/'labels.jsonl'
    saved = []
    if args.resume:
        with np.load(args.output/'candidates.npz', allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['ctrl'], bank[:, None, :, :])
            np.testing.assert_array_equal(archive['options'], OPTIONS)
        saved = [json.loads(line) for line in labels_path.read_text().splitlines()]
        if [(r['seed'], r['candidate']) for r in saved] != [(s, c) for s, c, _, _ in jobs[:len(saved)]] or any(
                not np.isclose(np.linalg.norm(r['impulse_ns']), args.impulse) for r in saved):
            raise ValueError('Saved label rows do not match the requested simulation panel')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(args.output/'candidates.npz', ctrl=bank[:, None, :, :], options=OPTIONS)
    before = time.monotonic()
    steps = sum(row['controls'] for row in saved)
    with (labels_path.open('a' if args.resume else 'w') as stream,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        for index, row in enumerate(pool.map(run_case, jobs[len(saved):]), start=len(saved)+1):
            stream.write(json.dumps(row)+'\n')
            stream.flush()
            steps += row['controls']
            print(index, '/', len(jobs), row['candidate'], row['nominal'],
                  row['minimum_successful_tested_cap_rad'], flush=True)
    model = ROOT/'S12/study_v2/model.xml'
    source = sha256(REFERENCE.read_bytes()).hexdigest()
    model_digest = sha256(sim.xml.encode()).hexdigest()
    if model_digest != sha256(model.read_bytes()).hexdigest():
        raise ValueError('Generated nominal S12 scene differs from its frozen model')
    (args.output/'complete.json').write_text(json.dumps(dict(task='S12', labels=len(jobs), seeds=seeds,
        source_sha256=source, model_sha256=model_digest, limits_rad=LIMITS, control_steps=steps,
        elapsed_sec=time.monotonic()-before), indent=2)+'\n')


if __name__ == '__main__':
    main()
