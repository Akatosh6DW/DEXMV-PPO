"""Train a fresh S15-style correction with the same push at varying times."""

import argparse
from dataclasses import fields
import json
from pathlib import Path
import sys

from flax import struct
import jax
import jax.numpy as jp
import mujoco

import run_s15_job as job
from orca_s05_env import PadData
from orca_s07_env import OrcaS07Grasp
from s13_runtime import digest, write_json


FIRST_STEP, LAST_STEP, FORCE_N, PULSE_STEPS = 100, 500, 9.6, 4


def randomized_force(step, start, direction):
    active = (step >= start) & (step < start + PULSE_STEPS)
    return jp.where(active, FORCE_N * direction, jp.zeros_like(direction))


@struct.dataclass
class PlannedForceData(PadData):
    planned_force: object


def with_planned_force(data):
    return PlannedForceData(**{field.name: getattr(data, field.name) for field in fields(PadData)},
                            planned_force=jp.zeros_like(data.external_force))


class RandomPushCylinder(OrcaS07Grasp):
    def reset(self, rng):
        state = super().reset(rng)
        start = jax.random.randint(jax.random.fold_in(rng, 160210), (), FIRST_STEP, LAST_STEP + 1)
        return state.replace(data=with_planned_force(state.data),
                             info=dict(state.info, s16_push_start=start))

    def step(self, state, action):
        force = randomized_force(state.info["step"], state.info["s16_push_start"], state.info["push_direction"])
        incoming = state.replace(data=state.data.replace(planned_force=force))
        nxt = super().step(incoming, action)
        return nxt.replace(info=dict(nxt.info, applied_push=force))

    def _step_physics(self, data, ctrl):
        advanced = self.native.call("forced_step", data.integration_words, ctrl, data.mocap_pos,
                                    data.planned_force)
        return with_planned_force(advanced)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--training-friction", type=float, default=1.)
    args, rest = parser.parse_known_args()

    def value(flag):
        return rest[rest.index(flag) + 1]

    if value("--stage") != "adapt" or value("--train-condition") != "push960":
        parser.error("Use an S15 adaptation command with push960")
    if not .6 <= args.training_friction <= 1.:
        parser.error("Keep training friction inside the tested range")
    output = Path(value("--output"))
    factory, original_train = job.make_env, job.runner.train.train
    training_factory = False

    def make_env(task, model, arm, reference, *, condition="nominal", **kwargs):
        nonlocal training_factory
        if condition == "push960" and training_factory:
            training_factory = False
            if task != "S07":
                raise ValueError("Only the F01 cylinder is registered for this diagnostic")
            env = RandomPushCylinder(model, arm, reference, **kwargs)
            if args.training_friction != 1.:
                compiled = env.mj_model
                compiled.geom_friction[compiled.geom_contype != 0, 0] *= args.training_friction
                mujoco.mj_setConst(compiled, mujoco.MjData(compiled))
            return env
        return factory(task, model, arm, reference, condition=condition, **kwargs)

    def train(*values, **kwargs):
        metadata = dict(pulses_per_episode=1, onset_steps=[FIRST_STEP, LAST_STEP],
            onset_distribution="discrete uniform, independent of direction", duration_control_steps=PULSE_STEPS,
            force_n=FORCE_N, training_friction_scale=args.training_friction,
            policy_observes_onset=False, evaluation_push_unchanged=True,
            source_sha256=digest(Path(__file__)), stage="development adaptation timing comparison")
        write_json(output/"random_push_config.json", metadata)
        path = output/"run_config.json"
        config = json.loads(path.read_text())
        config["random_push"] = metadata
        write_json(path, config)
        return original_train(*values, **kwargs)

    # run_s15_job constructs its training push environment before its fixed
    # push evaluation environment. Enable the variant for that one factory call.
    training_factory = True
    job.make_env, job.runner.train.train = make_env, train
    sys.argv = [sys.argv[0], *rest]
    try:
        job.main()
        if training_factory:
            raise RuntimeError("Randomized training environment was not constructed")
    finally:
        job.make_env, job.runner.train.train = factory, original_train


if __name__ == "__main__":
    main()
