"""Common physical-unit disturbance correction for three grasp policy families."""

import json
from pathlib import Path
import pickle

import jax
import jax.numpy as jp
import numpy as np

from run_s14_job import make_env, runner
from run_s14_motion_residual import motion_gate, zero_mean_copy
from mujoco_playground._src import wrapper
from s13_runtime import digest

INITIALIZE = runner.initialize_matched
METHODS = ("ppo", "guided", "residual")


def compose_correction(base, proposal, gain, arm, lowers, uppers, bound=.08):
    """Add the same requested angular increment; expose clipping separately.

    Residual parents retain their original reference tube. Absolute parents
    retain their joint limits. These feasible sets are intentionally not
    described as identical; saturation is an explicit comparison diagnostic.
    """
    scale = jp.full_like(lowers, .08) if arm == "residual" else (uppers-lowers)/2
    requested = bound * gain * jp.clip(proposal, -1., 1.)
    combined = jp.clip(base + requested/scale, -1., 1.)
    actual = (combined-base)*scale
    return combined, requested, actual


def load_parent(checkpoint, inp, method):
    if method not in METHODS:
        raise ValueError("Unregistered parent method")
    directory = checkpoint.parent
    if not (directory/"run_config.json").exists():
        directory = directory.parent
    config = json.loads((directory/"run_config.json").read_text())
    for key, expected in dict(method=method, actor_dim=123, critic_dim=140,
            model_sha256=digest(inp/"model.xml"),
            reference_sha256=digest(inp/"reference.npz")).items():
        if config.get(key) != expected:
            raise ValueError("Parent mismatch: " + key)
    if (config.get("s15", {}).get("stage") != "base" or "motion_residual" in config
            or config.get("standalone_grasp_policy") is False):
        raise ValueError("Use a standalone S15 base, not a composite or historical transfer")
    params = pickle.loads(checkpoint.read_bytes())
    if not all(np.isfinite(a).all() for a in jax.tree_util.tree_leaves(params)):
        raise ValueError("Nonfinite parent")
    return params, config


class DisturbanceCorrection(wrapper.Wrapper):
    def __init__(self, env, base_params):
        super().__init__(env)
        net, _ = INITIALIZE(env, 0, .1)
        self.base_policy = runner.networks.make_inference_fn(net)(base_params, deterministic=True)

    def reset(self, key):
        state = self.env.reset(key)
        return state.replace(info=dict(state.info, motion_latch=jp.float32(0),
            correction_requested=jp.zeros(17), correction_realized=jp.zeros(17),
            base_action=jp.zeros(17)), metrics=dict(state.metrics, motion_gate=jp.float32(0),
            correction_rms=jp.float32(0), correction_clip_fraction=jp.float32(0)))

    def step(self, state, action):
        base = self.base_policy(state.obs, jax.random.PRNGKey(0))[0]
        gain = jp.maximum(state.info["motion_latch"],
            motion_gate(state.obs["state"], state.info["step"], self.dt))
        combined, requested, realized = compose_correction(
            base, action, gain, self.arm, self._lowers, self._uppers)
        nxt = self.env.step(state, combined)
        return nxt.replace(info=dict(nxt.info, motion_latch=gain, base_action=base,
            correction_requested=requested, correction_realized=realized),
            metrics=dict(nxt.metrics, motion_gate=gain,
                correction_rms=jp.sqrt(jp.mean(realized**2)),
                correction_clip_fraction=jp.mean((jp.abs(requested-realized)>1e-6).astype(jp.float32))))


def evaluator(env, net, seeds, teacher=None):
    """Keep the historical metrics, adding force provenance for future renders."""
    inference = runner.networks.make_inference_fn(net)

    def evaluate(params):
        policy = inference(params, deterministic=True)

        def episode(key):
            state = env.reset(key)
            initial = state.data.qpos

            def step(carry, _):
                state, alive, key = carry
                key, subkey = jax.random.split(key)
                action = (policy(state.obs, subkey)[0] if teacher is None else
                    env.ctrl_to_action(teacher[jp.minimum(state.info["step"], len(teacher)-1)]))
                nxt = jax.lax.cond(alive, lambda s: env.step(s, action), lambda s: s, state)
                next_alive = alive & (nxt.done == 0)
                m = nxt.metrics
                trace = dict(obs=state.obs["state"], action=action, active=alive, alive=next_alive,
                    hold=jp.where(next_alive, m["pad_hold_sec"], 0), broad_hold=m["hold_sec"],
                    qpos=nxt.data.qpos, qvel=nxt.data.qvel, ctrl=nxt.data.ctrl,
                    mocap=nxt.data.mocap_pos, pad_audit=nxt.data.pad_audit,
                    pad_pair=m["pad_pair"], forbidden=m["forbidden_contact"],
                    contacts=m["contact_count"], thumb=m["thumb_contact"], released=m["released"],
                    cube_z=m["cube_z"], spawn_z=nxt.info["cube_spawn_pos"][2],
                    substep_penetration=m["substep_penetration"],
                    substep_forbidden=m["substep_forbidden"], substep_force_peak=m["substep_force_peak"],
                    requested_residual=nxt.info["requested_residual"],
                    effective_residual=nxt.info["effective_residual"], video_base=nxt.info["video_base"],
                    reward=jp.where(alive, nxt.reward, 0),
                    applied_force=jp.where(alive, nxt.info["applied_push"], jp.zeros(3)),
                    force_application_body=jp.int32(env.mj_model.body("cube").id),
                    input_time=state.info["step"]*env.dt,
                    motion_latch=nxt.info.get("motion_latch", jp.float32(0)),
                    correction_requested=nxt.info.get("correction_requested", jp.zeros(17)),
                    correction_realized=nxt.info.get("correction_realized", jp.zeros(17)),
                    correction_clip_fraction=m.get("correction_clip_fraction", jp.float32(0)))
                return (nxt, next_alive, key), trace

            return initial, jax.lax.scan(step, (state, jp.bool_(True),
                jax.random.fold_in(key, 987654)), None, length=800)[1]

        return jax.vmap(episode)(jax.vmap(jax.random.PRNGKey)(jp.asarray(seeds, jp.int32)))

    return jax.jit(evaluate)
