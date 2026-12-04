"""Isolate cylinder-support stability before closing the hand or moving support.

This is a model audit, not a new grasp benchmark. It preserves the original
initial states and effective contact time constant across integration steps.
"""

import argparse
from pathlib import Path
import shutil

import jax
import mujoco
import numpy as np

from run_s14_job import make_env, runner
from orca_native_physics import STATE_SPEC
from s13_runtime import digest, write_csv, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--noslip-iterations", type=int, choices=(0, 3), default=0)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), args.output/Path(__file__).name)
    inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
    env = make_env("S07", inp/"model.xml", "residual", inp/"reference.npz")
    seeds = list(range(141400, 141404))
    resets = {seed: np.asarray(env.reset(jax.random.PRNGKey(seed)).data.integration_words).copy()
              for seed in seeds}
    write_json(args.output/"config.json", dict(seeds=seeds, duration=1.5,
        timesteps=[.005, .0025, .001, .0005], friction_scales=[1., .6], multiccd=[False, True],
        noslip_iterations=args.noslip_iterations,
        model_sha256=digest(inp/"model.xml"), mujoco_version=mujoco.__version__,
        control="hold initial command; support stays fixed", contact_time_constant=.01,
        scope="Static-support model audit, NOT policy training or task success"))
    rows = []
    for friction in (1., .6):
        for multiccd in (False, True):
            for dt in (.005, .0025, .001, .0005):
                m = mujoco.MjModel.from_xml_path(str(inp/"model.xml"))
                np.testing.assert_allclose(m.geom_solref, np.broadcast_to([.008, 1.], m.geom_solref.shape))
                m.geom_solref[:, 0] = .01
                m.geom_friction[m.geom_contype != 0, 0] *= friction
                m.opt.timestep = dt
                m.opt.noslip_iterations = args.noslip_iterations
                if multiccd:
                    m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
                cube, support = m.geom("cube").id, m.geom("cube_support").id
                bid = m.body("cube").id
                qid = int(m.joint("cube_freejoint").qposadr[0])
                vid = int(m.joint("cube_freejoint").dofadr[0])
                for seed in seeds:
                    d = mujoco.MjData(m)
                    mujoco.mj_setState(m, d, resets[seed].view(np.float64), STATE_SPEC)
                    mujoco.mj_forward(m, d)
                    start = d.qpos[qid:qid+3].copy()
                    trace = []
                    for step in range(round(1.5/dt)):
                        mujoco.mj_step(m, d)
                        count, hand = 0, 0.
                        for ci, c in enumerate(d.contact[:d.ncon]):
                            if cube not in c.geom or c.dist > 0:
                                continue
                            force = np.zeros(6)
                            mujoco.mj_contactForce(m, d, ci, force)
                            other = c.geom2 if c.geom1 == cube else c.geom1
                            if other == support:
                                count += int(force[0] > 1e-5)
                            elif (m.geom(other).name or "").startswith("orca_"):
                                hand += max(force[0], 0.)
                        xyz = d.qpos[qid:qid+3].copy()
                        trace.append([d.time, *xyz, np.linalg.norm(d.qvel[vid:vid+3]), count, hand])
                    trace = np.asarray(trace)
                    if not np.isfinite(trace).all() or np.any(d.warning.number):
                        raise FloatingPointError("Native model warning or nonfinite static audit")
                    label = f"friction{friction}_multi{int(multiccd)}_dt{dt}_seed{seed}"
                    np.savez_compressed(args.output/f"{label}.npz", trace=trace, initial_position=start,
                        columns=np.asarray(["time", "x", "y", "z", "speed", "support_contacts", "hand_force"]))
                    rows.append(dict(friction=friction, multiccd=multiccd, dt=dt, seed=seed,
                        max_xy_displacement_m=float(np.linalg.norm(trace[:,1:3]-start[:2], axis=1).max()),
                        final_z_change_m=float(trace[-1,3]-start[2]), max_speed_mps=float(trace[:,4].max()),
                        mean_loaded_support_contacts=float(trace[:,5].mean()),
                        max_hand_contact_force_n=float(trace[:,6].max()), physics_steps=len(trace),
                        object_mass=float(m.body_mass[bid])))
                write_csv(args.output/"metrics.csv", rows)
                print(friction, multiccd, dt, [round(r["max_xy_displacement_m"]*1000,2) for r in rows[-4:]], flush=True)
    write_json(args.output/"summary.json", dict(status="completed", episodes=len(rows),
        physics_steps=sum(r["physics_steps"] for r in rows), rows=rows))


if __name__ == "__main__":
    main()
