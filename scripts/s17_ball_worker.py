"""Native S17 workers for the repo's pipe-only callback transport."""

import sys
import traceback

import mujoco
import numpy as np

from s12_physics_worker import STATE_SPEC, read_message, write_message
from s17_ball import BallGrasp, DT, GraspPlan, RESIDUAL_BOUND
from s17_formal_control import INCREMENT_BOUND


class BallWorker:
    def __init__(self, config):
        plan = {key: np.asarray(value) if isinstance(value, list) else value
                for key, value in config["plan"].items()}
        self.sim = BallGrasp(GraspPlan(**plan), **config["physics"])
        self.size = mujoco.mj_stateSize(self.sim.model, STATE_SPEC)
        self.residual = config["residual"]
        self.residual_after = config.get("residual_after", 0.)
        self.jitter = config["jitter"]
        self.push = config["push"]
        self.preload = config["preload"]
        self.course = config["course"]
        self.incremental = config.get("incremental", False)

    def pack(self, reward=0., done=False):
        sim = self.sim
        words = np.empty(self.size, np.float64)
        mujoco.mj_getState(sim.model, sim.data, words, STATE_SPEC)
        state = sim.observe(self.residual)
        privileged = np.r_[state, sim.data.actuator_force, sim.last_strain].astype(np.float32)
        return dict(words=words.view(np.uint32), state=state, privileged=privileged,
                    center=sim.center.astype(np.float32), reward=np.float32(reward), done=np.float32(done))

    def single(self, mode, *arrays):
        sim, preload = self.sim, self.preload
        if mode == "reset":
            seed = int(arrays[0][0])
            sim.reset(seed, jitter=self.jitter, push=self.push, preload=preload, course=self.course)
            return self.pack()
        if mode != "step":
            raise ValueError(mode)
        words, action, key, tick, last_center = arrays
        sim.set_episode(int(key[0]), jitter=self.jitter, push=self.push, preload=preload,
                        course=self.course)
        sim.step_count = int(tick[0])
        sim.previous_center = last_center.astype(np.float64)
        sim.data.warning.number[:] = 0
        mujoco.mj_setState(sim.model, sim.data, np.ascontiguousarray(words).view(np.float64), STATE_SPEC)
        sim.hold = sim.best = 0.
        normalized = np.clip(action, -1., 1.)
        if self.residual:
            time = (sim.step_count+1)*DT
            correction = RESIDUAL_BOUND*normalized if time >= self.residual_after else 0.
            target = sim.reference(time) + correction
        elif self.incremental:
            target = sim.data.ctrl + INCREMENT_BOUND*normalized
        else:
            target = sim.low+(normalized+1.)*.5*(sim.high-sim.low)
        row = sim.step(target)
        if not row["numerical_ok"]:
            sim.reset(int(key[0]), jitter=self.jitter, push=self.push, preload=preload, course=self.course)
        return self.pack(row["reward"], not row["alive"])


def main():
    mujoco.set_mju_user_warning(lambda message: print(message, file=sys.stderr, flush=True))
    config = read_message(sys.stdin.buffer)
    worker = BallWorker(config)
    write_message(sys.stdout.buffer, dict(ready=True, config=config))
    while True:
        try:
            mode, batch = read_message(sys.stdin.buffer)
        except EOFError:
            return
        try:
            result = [worker.single(mode, *arrays) for arrays in batch]
            write_message(sys.stdout.buffer, dict(result=result))
        except Exception:
            write_message(sys.stdout.buffer, dict(error=traceback.format_exc()))


if __name__ == "__main__":
    main()
