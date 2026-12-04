"""Numerical convergence audit at fixed control period and contact time constant.

MuJoCo 3.5 refsafe clamps positive solref time constants to at least 2*dt.
All contact geoms in this specific scene have the same authored solref. Make
the legacy effective 0.010 s explicit before decreasing the integration step,
otherwise changing dt also changes the effective contact stiffness.
"""

import argparse
from pathlib import Path
import shutil

import jax
import mujoco
import numpy as np

from run_s14_job import make_env, runner
from run_s14_workspace import WorkspaceTraining
from orca_s06_env import CylinderPhysics
from probe_s14_stochastic_competence import evaluator
from s13_runtime import digest, write_csv, write_json


def integration_step(env, dt):
    m = env.mj_model
    if dt not in (.005, .0025, .001, .0005):
        raise ValueError("Use an explicit audit integration step")
    np.testing.assert_allclose(m.geom_solref, np.broadcast_to([.008, 1.], m.geom_solref.shape))
    if m.npair or m.neq or m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_REFSAFE):
        raise ValueError("This audit assumes uniform automatic contacts with refsafe enabled")
    for field in (m.dof_solref, m.jnt_solref):
        if np.any(field[:, 0] < .01):
            raise ValueError("A non-contact constraint would change effective stiffness")
    m.geom_solref[:, 0] = .01
    m.opt.timestep = dt
    env._sim_dt = dt
    env._config.sim_dt = dt
    mujoco.mj_setConst(m, mujoco.MjData(m))
    env.native = CylinderPhysics(m, np.asarray(env.sensor_membership), env.contact_cone,
                                env.n_substeps, env._forbidden_gids, True)
    assert np.isclose(env.dt, .05) and env.n_substeps == round(.05/dt)
    return env


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--multiccd", action="store_true")
    p.add_argument("--noslip-iterations", type=int, choices=(0, 3), default=0)
    p.add_argument("--timesteps", type=float, nargs="+", default=[.005, .0025, .001])
    args = p.parse_args()
    if .005 not in args.timesteps:
        p.error("Include .005 for the same-collider clamp equivalence check")
    args.output.mkdir(parents=True, exist_ok=False)
    for name in (Path(__file__).name, "probe_s14_stochastic_competence.py", "run_s14_job.py"):
        shutil.copyfile(Path(__file__).with_name(name), args.output / name)
    inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
    seeds = list(range(141400, 141404))
    write_json(args.output / "config.json", dict(seeds=seeds, horizon=160, control_dt=.05,
        integration_dt=args.timesteps, multiccd=args.multiccd,
        noslip_iterations=args.noslip_iterations,
        contact_time_constant=.01, mujoco_version=mujoco.__version__,
        residual_action="zero", model_sha256=digest(inp/"model.xml"), reference_sha256=digest(inp/"reference.npz"),
        purpose="Numerical model audit only; NOT new benchmark performance or PPO improvement",
        documentation="https://mujoco.readthedocs.io/en/3.5.0/modeling.html#solver-parameters"))
    rows, equivalence_control_steps = [], 0
    for condition in ("nominal", "friction60"):
        def fresh():
            env = make_env("S07", inp/"model.xml", "residual", inp/"reference.npz",
                           condition=condition, pad_shaping=2., height_weight=5.)
            if args.multiccd:
                env.mj_model.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
            env.mj_model.opt.noslip_iterations = args.noslip_iterations
            return env
        legacy = WorkspaceTraining(fresh())
        net, params = runner.initialize_matched(legacy, 0, .1)
        old = jax.device_get(evaluator(legacy, net, seeds, True, horizon=160)(params))
        equivalence_control_steps += int(old["active"].sum())
        for dt in args.timesteps:
            env = WorkspaceTraining(integration_step(fresh(), dt))
            trace = jax.device_get(evaluator(env, net, seeds, True, horizon=160)(params))
            assert all(np.isfinite(v).all() for v in trace.values())
            np.testing.assert_array_equal(trace["action"], 0)
            if dt == .005:
                for key in old:
                    np.testing.assert_array_equal(old[key], trace[key], err_msg=key)
            np.savez_compressed(args.output/f"dt{dt}_{condition}.npz", **trace)
            for i, seed in enumerate(seeds):
                active = trace["active"][i].astype(bool)
                released = active & (trace["released"][i] > 0)
                depth = float(np.max(trace["substep_penetration"][i, released], initial=0))
                dirty = bool(np.any(trace["substep_forbidden"][i, released] > 0)) or depth > .003
                rows.append(dict(dt=dt, condition=condition, seed=seed, clean=not dirty,
                    hold_sec=float(trace["hold"][i].max()), final_hold_sec=float(trace["hold"][i,-1]),
                    active_steps=int(active.sum()), active_physics_substeps=int(active.sum())*env.n_substeps,
                    max_depth=depth, peak_force=float(np.max(trace["substep_force_peak"][i, active], initial=0))))
            write_csv(args.output/"episodes.csv", rows)
            print(dt, condition, [(r["hold_sec"], r["clean"], round(r["peak_force"],2)) for r in rows[-4:]], flush=True)
    write_json(args.output/"summary.json", dict(status="completed", same_collider_clamp_equivalence_passed=True,
        rows=rows, active_control_steps=sum(r["active_steps"] for r in rows),
        active_physics_substeps=sum(r["active_physics_substeps"] for r in rows),
        additional_equivalence_control_steps=equivalence_control_steps,
        additional_equivalence_physics_substeps=10*equivalence_control_steps,
        cost_note="Equivalence arms retain dt=.005 and the specified collider, before explicit solref clamping"))


if __name__ == "__main__":
    main()
