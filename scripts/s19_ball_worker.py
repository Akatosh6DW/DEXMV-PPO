"""Native S17 physics workers with an explicit S19 video mapping."""

import sys
import traceback

import mujoco
import numpy as np

from probe_s17_ball import load_plan
from s12_physics_worker import STATE_SPEC, read_message, write_message
from s17_ball import GraspPlan
from s17_ball_worker import BallWorker
from s17_formal_replay import SWEEP, condition_args, evaluate_one
from s19_ball_timing import TimedBallGrasp


def make_sim(plan, physics, mapping):
    delay, thumb, fingers, lag = mapping
    return TimedBallGrasp(plan, mapping=(delay, thumb, fingers), approach_lag=lag, **physics)


class MappedBallWorker(BallWorker):
    def __init__(self, config):
        plan = {key: np.asarray(value) if isinstance(value, list) else value
                for key, value in config['plan'].items()}
        self.sim = make_sim(GraspPlan(**plan), config['physics'], config['mapping'])
        self.size = mujoco.mj_stateSize(self.sim.model, STATE_SPEC)
        self.residual = config['residual']
        self.residual_after = config.get('residual_after', 0.)
        self.jitter = config['jitter']
        self.push = config['push']
        self.preload = config['preload']
        self.course = config['course']
        self.incremental = config.get('incremental', False)


def mapped_evaluate(task, mapping):
    plan, material, condition = task[:3]
    key = plan, material, condition
    if key not in SWEEP:
        SWEEP[key] = make_sim(load_plan(plan), condition_args(material, condition), mapping)
    return evaluate_one(task)


def main():
    mujoco.set_mju_user_warning(lambda message: print(message, file=sys.stderr, flush=True))
    config = read_message(sys.stdin.buffer)
    worker = None if config.get('evaluation') else MappedBallWorker(config)
    write_message(sys.stdout.buffer, dict(ready=True, config=config))
    while True:
        try:
            mode, tasks = read_message(sys.stdin.buffer)
        except EOFError:
            return
        try:
            if worker is None:
                if mode != 'evaluate':
                    raise ValueError(f'Unknown evaluation mode {mode}')
                result = [mapped_evaluate(task, config['mapping']) for task in tasks]
            else:
                result = [worker.single(mode, *args) for args in tasks]
            write_message(sys.stdout.buffer, dict(result=result))
        except Exception:
            write_message(sys.stdout.buffer, dict(error=traceback.format_exc()))


if __name__ == '__main__':
    main()
