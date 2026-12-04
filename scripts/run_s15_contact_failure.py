"""Reset irreversibly disqualified training episodes; keep evaluation unchanged."""

import json
from pathlib import Path
import sys

import jax.numpy as jp
import run_s15_acquisition_reward as shaped
from mujoco_playground._src import wrapper
from s13_runtime import digest, write_json


def finish_bad_contact(state, dt):
    m = state.metrics
    invalid = (m["released"] > 0) & ((m["substep_forbidden"] > 0) | (m["substep_penetration"] > .003))
    terminate = invalid & (state.done == 0)
    return state.replace(done=jp.maximum(state.done, terminate.astype(jp.float32)),
        reward=state.reward-50*dt*terminate,
        metrics=dict(m, quality_terminated=terminate.astype(jp.float32)))


class ContactFailureTraining(wrapper.Wrapper):
    def reset(self, rng):
        state = self.env.reset(rng)
        return state.replace(metrics=dict(state.metrics, quality_terminated=jp.float32(0)))

    def step(self, state, action):
        return finish_bad_contact(self.env.step(state, action), self.dt)


def main():
    def value(flag):
        return sys.argv[sys.argv.index(flag)+1]
    if value("--stage") != "base" or value("--method") != "ppo":
        raise ValueError("This diagnostic is a fresh no-video PPO training ablation")
    output = Path(value("--output"))
    original = shaped.job.runner.train.train

    def train(*values, **kwargs):
        kwargs["environment"] = ContactFailureTraining(kwargs["environment"])
        meta = dict(training_only=True, evaluation_changed=False, physics_changed=False,
            rule="after release: any forbidden support or penetration >3mm ends training episode",
            existing_terminal_not_penalized_twice=True, penalty="same -50*dt failure scale",
            strict_pad_loss_alone_is_not_terminal=True,
            source_sha256=digest(Path(__file__)), curriculum=False)
        write_json(output/"contact_failure_config.json",meta)
        for name in ("run_config.json","s15_config.json"):
            path = output/name
            config = json.loads(path.read_text())
            config["contact_failure_variant"] = meta
            write_json(path,config)
        return original(*values,**kwargs)

    shaped.job.runner.train.train = train
    try:
        shaped.main()
    finally:
        shaped.job.runner.train.train = original


if __name__ == "__main__":
    main()
