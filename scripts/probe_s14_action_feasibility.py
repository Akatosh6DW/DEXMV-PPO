"""Development-only bounded constant-residual search using SciPy DE.

No reference file or network is changed. This measures a restricted subset of
the existing action space; failure is not proof that feedback control is infeasible.
"""

import argparse
from pathlib import Path
import shutil

import jax
import jax.numpy as jp
import numpy as np
from scipy.optimize import differential_evolution

from run_s14_job import make_env, runner
from s13_runtime import digest, write_json, write_csv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--iterations", type=int, default=2)
    p.add_argument("--bound", type=float, default=.04)
    args = p.parse_args()
    if not 0 < args.bound < .08:
        p.error("Keep the diagnostic strictly inside the existing residual bound")
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), args.output / Path(__file__).name)
    inp = runner.ROOT / "artifacts/orca_benchmark_suite/S07/inputs"
    env = make_env("S07", inp / "model.xml", "residual", inp / "reference.npz",
                   condition="friction60", pad_shaping=2., height_weight=5.)
    selected = np.arange(7, 17)
    seeds = (141100, 141101)
    names = [env.mj_model.actuator(int(i)).name for i in selected]
    write_json(args.output / "protocol.json", dict(seeds=seeds, selected=selected.tolist(),
        actuator_names=names, bound_rad=args.bound, horizon=160, iterations=args.iterations,
        popsize=3, optimizer="scipy.optimize.differential_evolution", search_seed=14110,
        source_sha256=digest(Path(__file__)), model_sha256=digest(inp / "model.xml"),
        reference_sha256=digest(inp / "reference.npz"), physics_friction_scale=.6,
        scope="Training-only search; no PPO updates, no modified reference, no test seeds",
        objective="mean(original return + 10*best_hold); reject released forbidden contact or depth>3mm"))

    @jax.jit
    def evaluate(delta):
        action = jp.zeros(17).at[jp.asarray(selected)].set(delta / .08)
        def episode(seed):
            state = env.reset(jax.random.PRNGKey(seed))
            def step(carry, _):
                state, alive = carry
                nxt = jax.lax.cond(alive, lambda s: env.step(s, action), lambda s:s, state)
                m = nxt.metrics
                released = alive & (m["released"] > 0)
                row = dict(active=alive, reward=jp.where(alive, nxt.reward, 0),
                    hold=jp.where(alive, m["pad_hold_sec"], 0),
                    forbidden=released & (m["substep_forbidden"] > 0),
                    depth=jp.where(released, m["substep_penetration"], 0),
                    force=jp.where(alive, m["substep_force_peak"], 0))
                return (nxt, alive & (nxt.done == 0)), row
            return jax.lax.scan(step, (state, jp.bool_(True)), None, length=160)[1]
        return jax.vmap(episode)(jp.asarray(seeds, jp.int32))

    records, best = [], [float("inf"), None]
    def objective(delta):
        trace = jax.device_get(evaluate(jp.asarray(delta, jp.float32)))
        if not all(np.isfinite(x).all() for x in trace.values()):
            raise FloatingPointError("Nonfinite feasibility rollout")
        depth = trace["depth"].max(1)
        dirty = trace["forbidden"].any(1) | (depth > .003)
        hold = trace["hold"].max(1)
        score = np.where(dirty, -100 - 2000*np.maximum(depth-.003, 0),
                         trace["reward"].sum(1) + 10*hold)
        cost = -float(score.mean())
        row = dict(candidate=len(records), cost=cost, delta=np.asarray(delta).tolist(),
            hold_sec=hold.tolist(), released_depth=depth.tolist(), dirty=dirty.tolist(),
            peak_force=trace["force"].max(1).tolist(), active_steps=int(trace["active"].sum()))
        records.append(row)
        with (args.output / "candidates.jsonl").open("a") as stream:
            import json
            stream.write(json.dumps(row) + "\n")
        if cost < best[0]:
            best[:] = [cost, row]
            write_json(args.output / "best.json", row)
            print("BEST", row, flush=True)
        return cost

    objective(np.zeros(len(selected)))
    differential_evolution(objective, [(-args.bound, args.bound)]*len(selected),
        maxiter=args.iterations, popsize=3, seed=14110, polish=False, tol=0,
        x0=np.zeros(len(selected)))
    write_csv(args.output / "scores.csv", [dict(candidate=r["candidate"], cost=r["cost"],
        mean_hold_sec=float(np.mean(r["hold_sec"])), active_steps=r["active_steps"]) for r in records])
    write_json(args.output / "summary.json", dict(status="completed", candidates=len(records),
        best=best[1], active_control_steps=sum(r["active_steps"] for r in records),
        scheduled_vectorized_transitions=len(records)*len(seeds)*160,
        ppo_updates=0, warning="Restricted constant-action feasibility on training seeds, not generalization"))


if __name__ == "__main__":
    main()
