"""Collect soft/rigid ball labels from matched contact-timing and recovery trials."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from itertools import product
import json
from pathlib import Path
import time

import numpy as np

from probe_s17_ball import load_plan
from probe_s18_retarget import SIM_FIELDS
from s17_ball import DT, FINGERS, FRICTION
from s17_formal_control import MATERIAL
from s18_physics import ACTION_DIM, CONTEXTS, END, START, Context, World, actuator_axes
from s19_ball_timing import TimedBallGrasp
from train_s17_formal import PLAN


MAPPINGS = (
    (0., 0., 0., 0.), (-.30, 0., 0., 0.), (.30, 0., 0., 0.), (0., 0., .30, 0.),
    (-.30, -.10, .15, 0.), (0., .10, .10, 0.), (0., -.10, -.10, 0.),
    (0., 0., 0., .60), (-.30, 0., 0., .60), (-.30, -.10, .15, .60), (0., .10, .10, .60),
    (0., .20, .20, .60), (-.30, .20, .20, .60), (0., .30, .16, .60), (0., .16, .30, .60),
)
CAPS = (0., .001, .004, .01, .04)
SERVO_PROFILES = ((.7, .60), (.25, 1.20), (-.25, .70))
PROFILES = dict(CONTEXTS, rigid_s17=Context(None, 1., 3.75, (123,)),
                soft_s17=Context(10_000., 1., .80, (123,)))
SCENARIOS = ('rigid_s17', 'soft_s17', 'rigid_regular', 'soft_lower', 'soft_regular',
             'soft_slick', 'soft_stiffer')
WORLDS = {}


class MappedWorld(World):
    def __init__(self, context, candidate):
        self.context = PROFILES[context]
        self.soft = self.context.young is not None
        self.plan = load_plan(PLAN)
        material = MATERIAL['soft' if self.soft else 'rigid']
        delay, thumb, fingers, lag = MAPPINGS[candidate]
        self.sim = TimedBallGrasp(self.plan, timestep=material['timestep'], young=self.context.young,
                                  damping=material['damping'], friction=FRICTION*self.context.friction,
                                  mapping=(delay, thumb, fingers), approach_lag=lag)
        self.preload = material['preload']
        self.thumb = self.sim.thumb
        self.pad_ids = [self.sim.model.geom(f'orca_{finger}_tip_proxy_fit_02').id for finger in FINGERS[:4]]
        self.inward = self.plan.ctrl_press - self.plan.ctrl_touch
        mask = self.sim.model.geom_contype != 0
        self.sim.model.geom_friction[mask, 0] *= self.context.friction

    def start(self, seed):
        sim = self.sim
        sim.external_schedule.fill(0.)
        sim.scheduled_push = True
        sim.reset(seed, jitter=.002, preload=self.preload)
        self.endpoint = sim.reference(START*DT)
        self.rows = []
        for tick in range(START):
            row = sim.step(sim.reference((tick+1)*DT), precise=True)
            self.rows.append(row)
            if not row['alive']:
                break
        self.anchor = sim.center.copy()
        self.axes = actuator_axes(sim.model, sim.data, sim.dofids, self.pad_ids, self.inward, self.thumb)
        self.seed = seed


def servo(obs, gains):
    # Material and strain are simulated inputs. Pressing increases with slip
    # and is reduced near the strain bound. The lateral channels follow slip.
    strength, tracking = gains
    displacement, velocity = obs[:2], obs[3:5]
    slip = np.clip(np.linalg.norm(displacement)+np.linalg.norm(velocity), 0., 1.)
    pressure = strength*slip
    if obs[11] and obs[10] > .8:
        pressure -= (obs[10]-.8)*1.5
    lateral = tracking*(displacement+velocity)
    imbalance = .25*(obs[7:10].mean()-obs[6])*slip
    return np.clip([pressure, imbalance, *lateral], -1., 1.)


def collect(job):
    context, candidate, seed = job
    key = context, candidate
    if key not in WORLDS:
        # At most one material model lives in a worker at a time.
        WORLDS.clear()
        WORLDS[key] = MappedWorld(context, candidate)
    world = WORLDS[key]
    world.start(seed)
    sim = world.sim
    snapshot = copy(sim.data)
    fields = {field: copy(getattr(sim, field)) for field in SIM_FIELDS}
    origin = world.anchor.copy()
    prefix = list(world.rows)

    def branch(pushed, cap, gains):
        sim.data = copy(snapshot)
        for field, value in fields.items():
            setattr(sim, field, copy(value))
        world.anchor = origin.copy()
        world.rows = list(prefix)
        world.suffix(cap, pushed)
        steps = 0
        while len(world.rows) < END and world.rows[-1]['alive']:
            obs = world.obs()
            world.step(servo(obs, gains) if gains else np.zeros(ACTION_DIM), precise=True)
            steps += 1
        result = world.result()
        return dict(cap=cap, gains=gains, controls=steps, **result)

    nominal = branch(False, 0., None)
    trials = [branch(True, 0., None)]
    # Test every cap to allow for nonlinear changes in contact and strain.
    if len(prefix) == START and prefix[-1]['alive'] and nominal['phase_strain'][0] <= .30:
        trials.extend(branch(True, cap, gains) for cap, gains in product(CAPS[1:], SERVO_PROFILES))
    feasible = [trial['cap'] for trial in trials if trial['sustained']]
    return dict(context=context, candidate=candidate, seed=seed, nominal=nominal,
                trials=trials, minimum_successful_tested_cap_rad=min(feasible) if feasible else None,
                control_steps=len(prefix)+nominal['controls']+sum(item['controls'] for item in trials))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--contexts', choices=SCENARIOS, nargs='+', default=list(SCENARIOS))
    parser.add_argument('--candidates', type=int, choices=range(len(MAPPINGS)), nargs='+', default=list(range(len(MAPPINGS))))
    parser.add_argument('--seed-start', type=int, required=True)
    parser.add_argument('--count', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.count <= 0 or args.workers <= 0:
        parser.error('Positive seed count and workers are required')
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = list(product(args.contexts, args.candidates, range(args.seed_start, args.seed_start+args.count)))
    start = time.monotonic()
    with ((args.output/'labels.jsonl').open('w') as stream,
          ProcessPoolExecutor(max_workers=args.workers) as pool):
        controls = 0
        for number, row in enumerate(pool.map(collect, jobs, chunksize=args.count), start=1):
            stream.write(json.dumps(row)+'\n')
            stream.flush()
            controls += row['control_steps']
            if number % args.count == 0:
                print(number, '/', len(jobs), row['context'], row['candidate'], flush=True)
    complete = dict(labels=len(jobs), simulator_control_steps=controls, elapsed_sec=time.monotonic()-start,
                    mappings=MAPPINGS, caps=CAPS, servo_profiles=SERVO_PROFILES)
    (args.output/'complete.json').write_text(json.dumps(complete, indent=2)+'\n')


if __name__ == '__main__':
    main()
