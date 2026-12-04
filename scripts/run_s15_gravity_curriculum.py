"""Training-only object gravity assistance; final task is never made easier."""

import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
import run_s15_acquisition_reward as shaped
from s13_runtime import digest, write_json


def assist_object(env, scale):
    if not np.isfinite(scale) or not 0 <= scale <= 1:
        raise ValueError("Gravity scale must be finite and in [0,1]")
    model = env.mj_model
    if env.native.model is not model:
        raise ValueError("Native physics must own the same training model")
    oid = model.body("cube").id
    if np.any(model.body_gravcomp != 0):
        raise ValueError("Unexpected pre-existing gravity assistance")
    model.body_gravcomp[oid] = 1.-scale
    # MuJoCo gates compensation on the compiled nonzero-body count.
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return dict(object_body_id=oid, object_gravity_scale=scale,
        object_gravcomp=float(model.body_gravcomp[oid]),
        world_gravity_m_s2=model.opt.gravity.tolist(),
        hand_gravity_changed=False, training_only=True, evaluation_changed=False,
        reward_changed=False, reference_actions_used=False,
        note="Assisted training success is not full-gravity task success")


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--object-gravity-scale", type=float, required=True)
    args, rest = parser.parse_known_args()
    def value(flag):
        return rest[rest.index(flag)+1]
    if value("--stage") != "base" or value("--method") != "ppo":
        parser.error("This diagnostic starts a fresh no-video PPO baseline")
    if not np.isfinite(args.object_gravity_scale) or not 0 <= args.object_gravity_scale <= 1:
        parser.error("Invalid training gravity scale")
    output = Path(value("--output"))
    original = shaped.job.runner.train.train

    def train(*values, **kwargs):
        meta = assist_object(kwargs["environment"], args.object_gravity_scale)
        meta.update(source_sha256=digest(Path(__file__)), stage_online_budget=int(value("--steps")),
            stage="gravity_assisted_contact_acquisition", complete_curriculum=False)
        write_json(output/"gravity_curriculum_config.json", meta)
        for name in ("run_config.json", "s15_config.json"):
            path = output/name
            config = json.loads(path.read_text())
            config["gravity_curriculum"] = meta
            write_json(path, config)
        return original(*values, **kwargs)

    shaped.job.runner.train.train = train
    sys.argv = [sys.argv[0], *rest]
    try:
        shaped.main()
    finally:
        shaped.job.runner.train.train = original


if __name__ == "__main__":
    main()
