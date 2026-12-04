"""Allow the matched correction after support release, without event labels."""

import json
from pathlib import Path
import sys

import jax.numpy as jp
import run_s15_job as job
from s15_controllers import DisturbanceCorrection
from s13_runtime import digest, write_json


def phase_latch(current, step, dt):
    return jp.maximum(current, (step * dt >= 3.).astype(jp.float32))


class PhaseCorrection(DisturbanceCorrection):
    def step(self, state, action):
        # Only the intervention window changes; angular units and clipping stay.
        state = state.replace(info=dict(state.info, motion_latch=phase_latch(
            state.info["motion_latch"], state.info["step"], self.dt)))
        return super().step(state, action)


def main():
    def value(flag):
        return sys.argv[sys.argv.index(flag)+1]
    if value("--stage") != "adapt":
        raise ValueError("This ablation requires a frozen S15 base and fresh correction")
    output = Path(value("--output"))
    original_class, original_train = job.DisturbanceCorrection, job.runner.train.train

    def train(*values, **kwargs):
        meta = dict(name="phase_open", onset_sec=3., correction_bound_rad=.08,
            future_force_or_time_label_used=False, reward_changed=False,
            training_and_evaluation_same_gate=True, base_frozen=True,
            distinction="preventive plus reactive; not motion-triggered-only correction",
            source_sha256=digest(Path(__file__)))
        write_json(output/"correction_gate_config.json", meta)
        for name in ("run_config.json", "s15_config.json"):
            path = output/name
            config = json.loads(path.read_text())
            config["correction_gate_variant"] = meta
            write_json(path, config)
        return original_train(*values, **kwargs)

    job.DisturbanceCorrection, job.runner.train.train = PhaseCorrection, train
    try:
        job.main()
    finally:
        job.DisturbanceCorrection, job.runner.train.train = original_class, original_train


if __name__ == "__main__":
    main()
