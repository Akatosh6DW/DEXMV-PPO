"""Keep motion-triggered residual authority until physical episode reset.

Only the gate memory differs from the instantaneous motion pilot. The actor
still receives 123 inputs; the latch is controller state, not privileged data.
"""

import json
from pathlib import Path
import pickle
import sys

import jax
import jax.numpy as jp
import numpy as np

import run_s14_condition_mixture as mixture
import run_s14_job as job
import run_s14_motion_residual as instantaneous
from run_s14_phase_guard import load_base
from s13_runtime import digest, write_json


class LatchedMotionResidual(instantaneous.MotionResidual):
    def reset(self, key):
        state = super().reset(key)
        return state.replace(info=dict(state.info, motion_latch=jp.float32(0)))

    def step(self, state, action):
        base = self.base_policy(state.obs, jax.random.PRNGKey(0))[0]
        observed = instantaneous.motion_gate(state.obs["state"], state.info["step"], self.dt)
        gain = jp.maximum(state.info["motion_latch"], observed)
        correction = gain*jp.clip(action, -1., 1.)
        nxt = self.env.step(state, jp.clip(base+correction, -1., 1.))
        return nxt.replace(info=dict(nxt.info, motion_latch=gain),
            metrics=dict(nxt.metrics, motion_gate=gain,
                motion_correction_rms=.08*jp.sqrt(jp.mean(correction**2))))


def main():
    rest = sys.argv[1:]
    def value(flag):
        return rest[rest.index(flag)+1]
    output, inp = Path(value("--output")), Path(value("--input"))
    if output.exists():
        raise ValueError("Use a fresh output directory")
    # Preserve the logical transfer configuration next to a symlinked weight.
    base_checkpoint = Path(value("--checkpoint")).absolute()
    base = load_base(base_checkpoint, inp)
    initial = jax.device_get(instantaneous.zero_mean_copy(base))
    if not all(np.isfinite(a).all() for a in jax.tree_util.tree_leaves(initial)):
        raise ValueError("Nonfinite initialization")
    initial_dir = output.with_name(output.name+"_initialization")
    initial_dir.mkdir(parents=True, exist_ok=False)
    initial_checkpoint = initial_dir/"params.pkl"
    initial_checkpoint.write_bytes(pickle.dumps(initial))
    write_json(initial_dir/"run_config.json", dict(method="residual", actor_dim=123, critic_dim=140,
        model_sha256=digest(inp/"model.xml"), reference_sha256=digest(inp/"reference.npz"),
        initialization="zero-mean new correction; copied features, exploration and critic",
        base_checkpoint_sha256=digest(base_checkpoint), standalone_grasp_policy=False))
    rest[rest.index("--checkpoint")+1] = str(initial_checkpoint)
    original_factory, original_mixture_factory = job.make_env, mixture.make_env
    original_train = job.runner.train.train

    def factory(*args, **kwargs):
        return LatchedMotionResidual(original_factory(*args, **kwargs), base)

    def train(*args, **kwargs):
        metadata = dict(architecture="frozen video-residual actor plus latched motion-gated PPO correction",
            base_checkpoint=str(base_checkpoint), base_checkpoint_sha256=digest(base_checkpoint),
            action="q_ref + .08*clip(base_actor(obs)+latch*new_actor(obs), -1, 1)",
            gate="latch=max(previous_latch, motion_gate(obs)); reset latch=0 each physical episode",
            gate_velocity_actor_indices=[71, 72, 73], velocity_observation_scale=2.,
            gate_memory="episode_running_max", gate_in_actor_observation=False,
            future_event_label_used=False, condition_label_used=False,
            base_network_frozen=True, initial_new_mean_zero=True, reward_changed=False,
            total_residual_bound_rad=.08, correction_limit_rad=.08,
            training_and_evaluation_same_composition=True,
            deployment_requires="both networks and LatchedMotionResidual with reset; never new actor alone",
            trace_action="new network proposal; requested_residual is the applied total residual",
            source_sha256=digest(Path(__file__)),
            instantaneous_source_sha256=digest(Path(instantaneous.__file__)))
        write_json(output/"motion_residual_config.json", metadata)
        for name in ("run_config.json", "s14_config.json"):
            path = output/name
            config = json.loads(path.read_text())
            config["motion_residual"] = metadata
            if name == "s14_config.json":
                config["action"] = metadata["action"]
            write_json(path, config)
        return original_train(*args, **kwargs)

    job.make_env = mixture.make_env = factory
    job.runner.train.train = train
    sys.argv = [sys.argv[0], *rest]
    try:
        mixture.main()
    finally:
        job.make_env, mixture.make_env = original_factory, original_mixture_factory
        job.runner.train.train = original_train


if __name__ == "__main__":
    main()
