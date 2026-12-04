"""Collect reference labels for the S09/S10 random-orientation cylinder tasks."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from hashlib import sha256
from itertools import product
import json
import multiprocessing
from pathlib import Path
import time

import mujoco
import numpy as np

from s09_suspension import SuspendedCylinder
from s10_mobile_base import MobileCylinder
from s18_physics import actuator_axes


ROOT = Path(__file__).resolve().parents[1]/'artifacts/orca_benchmark_suite'
OPTIONS = ((0., 0., 0.), (-.25, 0., 0.), (.25, 0., 0.), (0., -.035, 0.),
           (0., 0., .04), (-.25, -.035, .04), (.25, -.035, .04))
LIMITS = (0., .01, .04, .08)
PULSE_TIME = 10.
DT = .05
_SIM = None


def variant(base, model, candidate, phase_start=0.):
    if candidate == 0:
        return np.array(base, copy=True)
    delay, thumb_bias, opposing_bias = OPTIONS[candidate]
    thumb = np.array([model.actuator(i).name.startswith('right_t-') for i in range(model.nu)])
    times = np.arange(1, len(base)+1)*DT
    phases = np.where(times[:, None] <= phase_start, times[:, None],
                      np.maximum(phase_start, times[:, None]-np.where(thumb, delay, 0.)))
    result = np.stack([np.interp(phases[:, i], times, base[:, i]) for i in range(model.nu)], axis=1)
    direction = base[-1] - base[int(round(phase_start/DT))]
    for group, magnitude in ((thumb, thumb_bias), (~thumb, opposing_bias)):
        direction[group] *= magnitude / max(1e-8, np.max(np.abs(direction[group])))
    progress = np.clip((times-phase_start)/1.5, 0., 1.)
    result = np.clip(result+progress[:, None]*direction, *model.actuator_ctrlrange.T)
    previous = np.zeros(model.nu)
    for i, target in enumerate(result):
        previous = np.clip(target, previous-.1, previous+.1)
        result[i] = previous
    return result.astype(np.float32)


def population(task, model, source, seeds):
    # Let the archived environment choose the exact reset and bank index.
    from run_s09_job import OrcaS09Grasp, jax, jp
    from orca_s10_env import OrcaS10Grasp

    if task == 'S09':
        env = OrcaS09Grasp(model, 'residual', source)
        phases = 0.
    else:
        selection = json.loads(source.read_text())
        env = OrcaS10Grasp(model, selection, 'residual')
        phases = env.native.sim.move_sec
    keys = jax.vmap(jax.random.PRNGKey)(jp.asarray(seeds))
    reset = jax.device_get(jax.jit(jax.vmap(env.reset))(keys))
    bank = np.asarray(env.reference_ctrl)
    if bank.ndim == 2:
        bank = bank[None, ...]
    candidate_bank = np.stack([[variant(base, env.mj_model, candidate, phases) for base in bank]
                                for candidate in range(len(OPTIONS))])
    cases = []
    for i, seed in enumerate(seeds):
        qpos, qvel = reset.data.qpos[i], reset.data.qvel[i]
        old_index = int(reset.info['reference_index'][i])
        cases.append(dict(seed=seed, index=old_index if task == 'S09' else 0,
                          position=qpos[env.oid:env.oid+3], quaternion=qpos[env.oid+3:env.oid+7],
                          velocity=qvel[env.dof:env.dof+3]))
    return cases, candidate_bank


def initialize(task, xml, selection):
    global _SIM
    if task == 'S09':
        _SIM = SuspendedCylinder(xml)
    else:
        _SIM = MobileCylinder(xml, template=selection['template'], rule=selection['rule'],
                              roll=selection.get('roll', 0.))


def replay(job):
    case, candidate, reference, impulse = job
    sim = _SIM
    sim.reset(case['position'], case['quaternion'], velocity=case['velocity'])
    rows = []
    pulse_tick = round(PULSE_TIME/DT)
    for control in reference[:pulse_tick]:
        rows.append(sim.step(control))
        if not rows[-1]['alive']:
            break
    prefix = list(rows)
    ready = len(rows) == pulse_tick and all(row['valid'] for row in rows[-4:])
    snapshot = copy(sim.data)
    state = sim.hold, sim.best, sim.ever_forbidden, sim.max_depth
    center = sim.data.qpos[sim.oid:sim.oid+3].copy()
    direction = np.random.default_rng(case['seed'] + 2811).uniform(0., 2*np.pi)
    force_vector = impulse*np.array([np.cos(direction), np.sin(direction), 0.])
    axes = None
    if ready:
        model = sim.model
        dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        pads = [model.geom(f'orca_{f}_tip_proxy_fit_02').id for f in ('thumb','index','middle','ring')]
        thumb = np.array([model.actuator(i).name.startswith('right_t-') for i in range(model.nu)])
        axes = actuator_axes(model, sim.data, dofs, pads, reference[-1]-reference[0], thumb)

    def finish(pushed, cap):
        sim.data = copy(snapshot)
        sim.hold, sim.best, sim.ever_forbidden, sim.max_depth = state
        tail = []
        if len(prefix) != pulse_tick or not prefix[-1]['alive']:
            return dict(success30=False, recovered=False, controls=0, applied=False, peak_residual_rad=0.)
        if pushed:
            sim.data.qvel[sim.dof:sim.dof+3] += force_vector/sim.model.body_mass[sim.body]
            mujoco.mj_forward(sim.model, sim.data)
        peak = 0.
        for control in reference[pulse_tick:]:
            if cap:
                drift = sim.data.qpos[sim.oid:sim.oid+3]-center
                vel = sim.data.qvel[sim.dof:sim.dof+3]
                press = np.clip(np.linalg.norm(drift[:2])/.006 + np.linalg.norm(vel[:2])/.12, 0., 1.)
                lateral = np.clip(drift[:2]/.01 + vel[:2]/.18, -1., 1.)
                residual = np.clip(.08*(axes @ np.r_[press, 0., lateral]), -cap, cap)
                control = control + residual
                peak = max(peak, float(np.max(np.abs(residual))))
            tail.append(sim.step(control))
            if not tail[-1]['alive']:
                break
        full = len(tail)+pulse_tick == len(reference) and tail[-1]['alive']
        recovered = (pushed and ready and full and len(tail) > 20 and all(row['valid'] for row in tail[20:])
                     and not sim.ever_forbidden and sim.max_depth <= .003)
        return dict(success30=bool(full and tail[-1]['success30']), recovered=bool(recovered),
                    controls=len(tail), applied=pushed, peak_residual_rad=peak)

    nominal = finish(False, 0.)
    trials = [dict(cap=cap, **finish(True, cap)) for cap in LIMITS] if ready else []
    feasible = [row['cap'] for row in trials if row['recovered']]
    return dict(seed=case['seed'], source_index=case['index'], candidate=candidate, nominal=nominal['success30'],
                ready=ready, impulse_ns=force_vector.tolist(), trials=trials,
                minimum_successful_tested_cap_rad=min(feasible) if feasible else None,
                controls=len(prefix)+nominal['controls']+sum(row['controls'] for row in trials))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('S09', 'S10'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed-start', type=int, required=True)
    parser.add_argument('--count', type=int, default=8)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--candidates', type=int, choices=range(len(OPTIONS)), nargs='+', default=list(range(len(OPTIONS))))
    parser.add_argument('--impulse', type=float, default=.012)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.count, args.workers) < 1 or not np.isfinite(args.impulse) or args.impulse <= 0:
        parser.error('Counts and impulse must be positive')
    model = ROOT/args.task/'inputs/model.xml'
    source = model.with_name('reference.npz' if args.task == 'S09' else 'selection_v2.json')
    selection = json.loads(source.read_text()) if args.task == 'S10' else None
    seeds = range(args.seed_start, args.seed_start+args.count)
    cases, bank = population(args.task, model, source, seeds)
    jobs = [(case, candidate, bank[candidate, case['index']], args.impulse)
            for candidate, case in product(args.candidates, cases)]
    labels_path = args.output/'labels.jsonl'
    saved = []
    if args.resume:
        with np.load(args.output/'candidates.npz', allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive['ctrl'], bank)
            np.testing.assert_array_equal(archive['options'], OPTIONS)
        saved = [json.loads(line) for line in labels_path.read_text().splitlines()]
        expected = [(case['seed'], candidate, case['index']) for case, candidate, _, _ in jobs[:len(saved)]]
        if [(r['seed'], r['candidate'], r['source_index']) for r in saved] != expected or any(
                not np.isclose(np.linalg.norm(r['impulse_ns']), args.impulse) for r in saved):
            raise ValueError('Saved label rows do not match the requested simulation panel')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(args.output/'candidates.npz', ctrl=bank, options=OPTIONS)
    start = time.monotonic()
    steps = sum(row['controls'] for row in saved)
    with (labels_path.open('a' if args.resume else 'w') as stream,
          ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn'),
                              initializer=initialize, initargs=(args.task, model.read_text(), selection)) as pool):
        for row in pool.map(replay, jobs[len(saved):]):
            stream.write(json.dumps(row)+'\n')
            stream.flush()
            steps += row['controls']
            print(row['candidate'], row['seed'], row['nominal'], row['minimum_successful_tested_cap_rad'], flush=True)
    (args.output/'complete.json').write_text(json.dumps(dict(task=args.task, labels=len(jobs), seeds=list(seeds),
        model_sha256=sha256(model.read_bytes()).hexdigest(), source_sha256=sha256(source.read_bytes()).hexdigest(),
        limits_rad=LIMITS, control_steps=steps, elapsed_sec=time.monotonic()-start), indent=2)+'\n')


if __name__ == '__main__':
    main()
