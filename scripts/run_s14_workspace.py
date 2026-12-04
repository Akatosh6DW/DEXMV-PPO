"""End training episodes after the object escapes the fixed hand workspace.

Evaluation is unchanged. This is a training failure boundary, never a success
filter or an omitted test episode. The original drop penalty is applied once.
"""

import argparse
from pathlib import Path
import sys

import jax.numpy as jp

import run_s14_transition as transition
from mujoco_playground._src import wrapper
from s13_runtime import digest, write_json


class WorkspaceTraining(wrapper.Wrapper):
    def __init__(self, env, radius=.15):
        super().__init__(env)
        if not .10 <= radius <= .30:
            raise ValueError("Use an explicit 10--30 cm training workspace")
        self.radius = float(radius)

    def reset(self, rng):
        state = self.env.reset(rng)
        return state.replace(metrics=dict(state.metrics, workspace_escape=jp.float32(0)))

    def terminate_escape(self, state):
        distance = jp.linalg.norm(self.env._cube_pos(state.data) - state.info["cube_spawn_pos"])
        escape = (distance > self.radius) & (state.done == 0)
        return state.replace(done=jp.maximum(state.done, escape.astype(jp.float32)),
            reward=state.reward - 50*self.env.dt*escape,
            metrics=dict(state.metrics, workspace_escape=escape.astype(jp.float32)))

    def step(self, state, action):
        return self.terminate_escape(self.env.step(state, action))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--workspace-radius", type=float, default=.15)
    args, rest = parser.parse_known_args()
    output = Path(rest[rest.index("--output") + 1])
    original = transition.job.runner.train.train

    def train(*values, **kwargs):
        kwargs["environment"] = WorkspaceTraining(kwargs["environment"], args.workspace_radius)
        write_json(output / "workspace_config.json", dict(radius_m=args.workspace_radius,
            training_only=True, evaluation_changed=False, terminal_penalty="original -50*dt once",
            checkpoint_mean_std_unchanged=True, source_sha256=digest(Path(__file__)),
            failure_reason="object more than radius from spawn; original vertical-drop check remains"))
        return original(*values, **kwargs)

    transition.job.runner.train.train = train
    sys.argv = [sys.argv[0], *rest]
    try:
        transition.main()
    finally:
        transition.job.runner.train.train = original


if __name__ == "__main__":
    main()
