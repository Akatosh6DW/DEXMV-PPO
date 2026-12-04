"""Reward contact-region margin without relaxing the frozen S07 pad criterion."""

import argparse
from dataclasses import fields
import json
from pathlib import Path
import sys

from flax import struct
import jax.numpy as jp
import mujoco
import numpy as np

import run_s14_critic as training
import run_s14_job as job
from mujoco_playground._src import wrapper
from orca_s05_env import PadData
from orca_s06_env import CylinderPhysics, FINGERS
from s13_runtime import digest, write_json


def geometric_quality(point, normal, finger, tip=True):
    if not tip:
        return 0.
    distal = (point[2]-(.015 if finger == 0 else .024)+.002)/.004
    facing = (-normal[0]-.7+.05)/.15
    lateral = (.5-abs(normal[1])+.05)/.15
    return float(np.clip(min(distal, facing, lateral), 0., 1.))


def loaded_contact_quality(model, data):
    cube = model.geom("cube").id
    load, quality = np.zeros(3), np.zeros(3)
    for ci, c in enumerate(data.contact[:data.ncon]):
        if cube not in c.geom or c.dist > 0:
            continue
        gid = int(c.geom2 if c.geom1 == cube else c.geom1)
        name = model.geom(gid).name or ""
        finger = next((i for i, f in enumerate(FINGERS) if name.startswith(f"orca_{f}_")), None)
        if finger is None:
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, ci, force)
        if force[0] <= 1e-5:
            continue
        bid = model.geom_bodyid[gid]
        rotation = data.xmat[bid].reshape(3, 3)
        point = (c.pos-data.xpos[bid]) @ rotation
        normal = (c.frame[:3]*(1 if c.geom1 == gid else -1)) @ rotation
        load[finger] += force[0]
        quality[finger] += force[0]*geometric_quality(point, normal, finger,
            name.startswith(f"orca_{FINGERS[finger]}_tip_"))
    score = quality/np.maximum(load, 1e-9)*np.clip(load/.02, 0., 1.)
    return np.float32(score.min())


@struct.dataclass
class MarginData(PadData):
    contact_margin_quality: object


class MarginPhysics(CylinderPhysics):
    def pack(self, data):
        base = super().pack(data)
        return MarginData(**{f.name:getattr(base, f.name) for f in fields(PadData)},
                          contact_margin_quality=loaded_contact_quality(self.model, data))


class PadMarginReward(wrapper.Wrapper):
    def __init__(self, env, weight=5.):
        super().__init__(env)
        if not 0 <= weight <= 20:
            raise ValueError("Invalid bounded contact-margin weight")
        self.margin_weight = float(weight)
        raw = env.unwrapped
        raw.native = MarginPhysics(raw.mj_model, np.asarray(raw.sensor_membership),
            raw.contact_cone, raw.n_substeps, raw._forbidden_gids, True)

    def reset(self, key):
        state = self.env.reset(key)
        return state.replace(metrics=dict(state.metrics, contact_margin_quality=jp.float32(0)))

    def step(self, state, action):
        nxt = self.env.step(state, action)
        clean = (nxt.metrics["substep_forbidden"] == 0) & (nxt.metrics["substep_penetration"] <= .003)
        active = clean & (nxt.metrics["released"] > 0) & (nxt.done == 0)
        quality = jp.where(active, nxt.data.contact_margin_quality, 0.)
        return nxt.replace(reward=nxt.reward+self.margin_weight*self.dt*quality,
            metrics=dict(nxt.metrics, contact_margin_quality=quality))


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--margin-weight", type=float, default=5.)
    args, rest = p.parse_known_args()
    output = Path(rest[rest.index("--output")+1])
    if output.exists():
        p.error("Use a fresh output directory")
    original_factory, original_train = job.make_env, job.runner.train.train

    def factory(*values, **kwargs):
        return PadMarginReward(original_factory(*values, **kwargs), args.margin_weight)

    def train(*values, **kwargs):
        meta = dict(weight=args.margin_weight, reward="weight*dt*min_finger_load_weighted_quality",
            quality="min of clipped distal, facing and lateral margins; non-tip contact scores zero",
            distal_transition_m=[-.002, .002], normal_transition=[-.05, .1], load_saturation_n=.02,
            measured_at="last native substep; success still audited over every substep",
            gate="released and alive and clean; no binary pad-pair gate",
            success_criteria_changed=False, observations_changed=False, physics_changed=False,
            deployment_wrapper_required=False, source_sha256=digest(Path(__file__)))
        write_json(output/"pad_margin_config.json", meta)
        config = json.loads((output/"s14_config.json").read_text())
        config.update(reward="historical plus contact margin", pad_margin_reward=meta)
        write_json(output/"s14_config.json", config)
        return original_train(*values, **kwargs)

    job.make_env, job.runner.train.train = factory, train
    sys.argv = [sys.argv[0], *rest]
    try:
        training.main()
    finally:
        job.make_env, job.runner.train.train = original_factory, original_train


if __name__ == "__main__":
    main()
