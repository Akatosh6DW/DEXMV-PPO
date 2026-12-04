"""Learn a motion-gated correction over a frozen video-residual controller.

This is an explicit two-network controller, not a standalone fine-tuned actor.
The gate reads only measured object velocity and the known release clock.
"""

import copy
import json
from pathlib import Path
import pickle
import sys

import jax
import jax.numpy as jp
import numpy as np

import run_s14_condition_mixture as mixture
import run_s14_job as job
from run_s14_phase_guard import load_base
from mujoco_playground._src import wrapper
from s13_runtime import digest, write_json


def motion_gate(actor_obs, step, dt):
    # The public actor observation stores world object velocity multiplied by 2.
    speed = jp.linalg.norm(actor_obs[..., 71:74]/2, axis=-1)
    return jp.where(step*dt >= 3., jp.clip((speed-.02)/.08, 0., 1.), 0.)


def zero_mean_copy(params):
    result = copy.deepcopy(params)
    head = result[1]["params"]["hidden_2"]
    if head["bias"].shape != (34,):
        raise ValueError("Expected 17 means and 17 scale parameters")
    head["kernel"] = jp.asarray(head["kernel"]).at[:, :17].set(0.)
    head["bias"] = jp.asarray(head["bias"]).at[:17].set(0.)
    return result


class MotionResidual(wrapper.Wrapper):
    def __init__(self, env, base_params):
        super().__init__(env)
        net, _ = job.runner.initialize_matched(env, 0, .1)
        self.base_policy = job.runner.networks.make_inference_fn(net)(base_params, deterministic=True)

    def reset(self, key):
        state = self.env.reset(key)
        return state.replace(metrics=dict(state.metrics, motion_gate=jp.float32(0),
            motion_correction_rms=jp.float32(0)))

    def step(self, state, action):
        base = self.base_policy(state.obs, jax.random.PRNGKey(0))[0]
        gain = motion_gate(state.obs["state"], state.info["step"], self.dt)
        correction = gain*jp.clip(action, -1., 1.)
        applied = jp.clip(base+correction, -1., 1.)
        nxt = self.env.step(state, applied)
        return nxt.replace(metrics=dict(nxt.metrics, motion_gate=gain,
            motion_correction_rms=.08*jp.sqrt(jp.mean(correction**2))))


def main():
    rest = sys.argv[1:]
    def value(flag):
        return rest[rest.index(flag)+1]
    output, inp = Path(value("--output")), Path(value("--input"))
    if output.exists():
        raise ValueError("Use a fresh output directory")
    base_checkpoint = Path(value("--checkpoint"))
    base = load_base(base_checkpoint, inp)
    initial = jax.device_get(zero_mean_copy(base))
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
        return MotionResidual(original_factory(*args, **kwargs), base)

    def train(*args, **kwargs):
        metadata = dict(architecture="frozen video-residual actor plus motion-gated PPO correction",
            base_checkpoint=str(base_checkpoint.resolve()), base_checkpoint_sha256=digest(base_checkpoint),
            action="q_ref + .08*clip(base_actor(obs)+gate(obs)*new_actor(obs), -1, 1)",
            gate="zero before 3s; clip((object_speed_m_s-.02)/.08,0,1) afterwards",
            gate_velocity_actor_indices=[71, 72, 73], velocity_observation_scale=2.,
            future_event_label_used=False, condition_label_used=False,
            base_network_frozen=True, initial_new_mean_zero=True, reward_changed=False,
            total_residual_bound_rad=.08, correction_limit_rad=.08,
            training_and_evaluation_same_composition=True,
            deployment_requires="both networks and MotionResidual; never load the new actor alone",
            trace_action="new network proposal; requested_residual is the applied total residual",
            source_sha256=digest(Path(__file__)))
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
