"""Protect acquisition with a frozen controller, then fine-tune holding via PPO.

This is a phase-gated composite controller, NOT a standalone updated network.
Both old and new controllers retain the video-reference residual formulation.
The gate is the existing support-release time, never a disturbance label.
"""

import argparse
import json
from pathlib import Path
import pickle
import sys

import jax
import jax.numpy as jp

import run_s14_critic as training
import run_s14_job as job
from mujoco_playground._src import wrapper
from s13_runtime import digest, write_json


class PhaseGuard(wrapper.Wrapper):
    def __init__(self, env, base_params, switch_sec=3.):
        super().__init__(env)
        if not 0 <= switch_sec <= 3.:
            raise ValueError("Switch must lie in acquisition, no later than support release")
        self.switch_step = int(round(switch_sec / env.dt))
        if abs(self.switch_step * env.dt - switch_sec) > 1e-6:
            raise ValueError("Switch must be on a control-step boundary")
        net, _ = job.runner.initialize_matched(env, 0, .1)
        self.base_policy = job.runner.networks.make_inference_fn(net)(base_params, deterministic=True)

    def step(self, state, action):
        base_action = self.base_policy(state.obs, jax.random.PRNGKey(0))[0]
        applied = jp.where(state.info["step"] < self.switch_step, base_action, action)
        return self.env.step(state, applied)


def load_base(checkpoint, inp):
    directory = checkpoint.parent
    if not (directory / "run_config.json").exists():
        directory = directory.parent
    meta = json.loads((directory / "run_config.json").read_text())
    if ("motion_residual" in meta or meta.get("standalone_grasp_policy") is False
            or any((directory / name).exists() for name in ("phase_guard_config.json", "motion_residual_config.json"))):
        raise ValueError("Do not silently flatten a composite checkpoint into a base policy")
    for field, expected in dict(method="residual", actor_dim=123, critic_dim=140,
            model_sha256=digest(inp / "model.xml"),
            reference_sha256=digest(inp / "reference.npz")).items():
        if meta[field] != expected:
            raise ValueError("Base checkpoint mismatch: " + field)
    # Checkpoints are trusted local artifacts, never arbitrary downloaded pickle.
    return pickle.loads(checkpoint.read_bytes())


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--base-checkpoint", required=True, type=Path)
    parser.add_argument("--switch-sec", type=float, default=3.)
    args, rest = parser.parse_known_args()
    def value(flag):
        return rest[rest.index(flag) + 1]
    inp, output = Path(value("--input")), Path(value("--output"))
    if output.exists():
        parser.error("Use a fresh output directory")
    base = load_base(args.base_checkpoint, inp)
    original_factory, original_train = job.make_env, job.runner.train.train

    def factory(*values, **kwargs):
        return PhaseGuard(original_factory(*values, **kwargs), base, args.switch_sec)

    def train(*values, **kwargs):
        write_json(output / "phase_guard_config.json", dict(
            architecture="frozen acquisition, learned holding; both video residual controllers",
            base_checkpoint=str(args.base_checkpoint.resolve()),
            base_checkpoint_sha256=digest(args.base_checkpoint), switch_sec=args.switch_sec,
            action="q_ref + .08 * (base_action if t < switch_sec else PPO_action)",
            initial_policy_checkpoint=value("--checkpoint"),
            evaluation_uses_same_gate=True, event_label_used=False,
            deployment_requires="PhaseGuard plus frozen base weights and learned weights",
            source_sha256=digest(Path(__file__))))
        return original_train(*values, **kwargs)

    job.make_env, job.runner.train.train = factory, train
    sys.argv = [sys.argv[0], *rest]
    try:
        training.main()
    finally:
        job.make_env, job.runner.train.train = original_factory, original_train


if __name__ == "__main__":
    main()
