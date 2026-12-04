"""Search bounded constant corrections from one fixed post-push state.

This deliberately selected development-state search is not a learned policy,
not an independent success-rate estimate and not proof of impossibility if it
fails. A fixed native integration state is restored for every candidate.
"""

import argparse
import json
from pathlib import Path
import pickle
import shutil
import sys

import jax
import jax.numpy as jp
import numpy as np
from scipy.optimize import differential_evolution

from run_s14_job import make_env, runner
from run_s14_latched_motion import LatchedMotionResidual
from run_s14_phase_guard import load_base
from s14_assets import model_assets
from s13_runtime import digest, write_json, write_csv


def score_trace(trace):
    active = np.asarray(trace["active"], bool)
    valid = active & (trace["hold"] > 0) & trace["alive"]
    # Continuation starts at input step 201; registered recovery windows start
    # at global steps 204..264 and require 40 consecutive valid outputs.
    window = any(valid[start:start+40].all() for start in range(3,64)
                 if start+40 <= len(valid))
    dirty = bool(np.any(trace["forbidden"][active]) or np.max(trace["depth"][active], initial=0) > .003)
    hold = float(np.max(trace["hold"][active], initial=0))
    depth = float(np.max(trace["depth"][active], initial=0))
    value = (-100.-2000*max(depth-.003,0) if dirty else
             float(np.sum(trace["reward"][active]))+20*hold+100*window)
    return dict(cost=-value, short_clean_window=bool(window and not dirty), dirty=dirty,
        strict_hold_sec=hold, active_steps=int(active.sum()), max_penetration_m=depth,
        peak_force_n=float(np.max(trace["force"][active], initial=0)),
        terminal_alive=bool(trace["alive"][-1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=140002)
    p.add_argument("--iterations", type=int, default=2)
    args = p.parse_args()
    if not 140000 <= args.seed < 140032 or not 0 <= args.iterations <= 3:
        p.error("Use a development case and at most three diagnostic search generations")
    if jax.default_backend() != "cpu":
        p.error("Use the registered CPU diagnostic backend")
    args.output.mkdir(parents=True, exist_ok=False)
    source_dir = args.output/"sources"
    source_dir.mkdir()
    hashes = {}
    for module in list(sys.modules.values()):
        path = Path(getattr(module, "__file__", "") or "")
        if path.is_file() and path.resolve().parent == Path(__file__).resolve().parent:
            target = source_dir/path.name
            shutil.copyfile(path, target)
            hashes[path.name] = digest(target)
    inp = args.input
    base = load_base(args.checkpoint, inp)
    env = LatchedMotionResidual(make_env("S07", inp/"model.xml", "residual",
        inp/"reference.npz", condition="push960", pad_shaping=2., height_weight=5.), base)
    advance = jax.jit(env.step)
    state = env.reset(jax.random.PRNGKey(args.seed))
    prefix_rows = []
    for i in range(201):
        if bool(state.done):
            raise ValueError("Chosen case terminated before the post-push diagnostic state")
        state = advance(state, jp.zeros(17))
        prefix_rows.append(dict(step=i, hold=float(state.metrics["pad_hold_sec"]),
            dirty=bool(state.metrics["released"] and (state.metrics["substep_forbidden"]
                       or state.metrics["substep_penetration"] > .003))))
    if bool(state.done) or prefix_rows[199]["hold"] <= 0 or any(r["dirty"] for r in prefix_rows):
        raise ValueError("The prefix is not an eligible clean pre-push grasp")
    snapshot = jax.device_get(state)
    (args.output/"prefix_state.pkl").write_bytes(pickle.dumps(snapshot))
    write_json(args.output/"protocol.json", dict(seed=args.seed, backend=jax.default_backend(),
        jax_precision=jax.config.jax_default_matmul_precision,
        start_input_step=201, short_horizon=103, final_horizon=599,
        optimizer="scipy differential_evolution", generations=args.iterations, popsize=3,
        optimizer_seed=142205, action_dimensions=17, proposal_bound_rad=.08,
        total_residual_bound_rad=.08, source_sha256=hashes,
        checkpoint_sha256=digest(args.checkpoint), model_sha256=digest(inp/"model.xml"),
        reference_sha256=digest(inp/"reference.npz"), model_assets_sha256=model_assets(inp/"model.xml"),
        prefix=prefix_rows, ppo_updates=0,
        limitation="Selected single development state; constant corrections only. No generalization or impossibility claim."))

    def continuation(horizon):
        @jax.jit
        def rollout(initial, proposal):
            def step(carry, _):
                current, active = carry
                nxt = jax.lax.cond(active, lambda s:env.step(s,proposal), lambda s:s, current)
                m = nxt.metrics
                row = dict(active=active, alive=active & (nxt.done == 0),
                    hold=m["pad_hold_sec"], reward=jp.where(active,nxt.reward,0),
                    depth=m["substep_penetration"], forbidden=m["substep_forbidden"] > 0,
                    force=m["substep_force_peak"], qpos=nxt.data.qpos,
                    integration_words=nxt.data.integration_words,
                    requested_residual=nxt.info["requested_residual"])
                return (nxt,active & (nxt.done == 0)), row
            return jax.lax.scan(step,(initial,jp.bool_(True)),None,length=horizon)[1]
        return rollout

    short, full = continuation(103), continuation(599)
    zero = np.zeros(17,np.float32)
    baseline = jax.device_get(short(state,jp.asarray(zero)))
    # Interleave a nonzero rollout before replaying the zero candidate. This
    # catches missing native-state restoration, not just deterministic reset.
    interleaved = jax.device_get(short(state,jp.full(17,.1)))
    repeated = jax.device_get(short(state,jp.asarray(zero)))
    for key in baseline:
        np.testing.assert_array_equal(baseline[key],repeated[key])
    np.savez_compressed(args.output/"baseline_short.npz",**baseline)
    records = []
    best = [float("inf"),zero]
    def objective(delta):
        trace = jax.device_get(short(state,jp.asarray(delta/.08,jp.float32)))
        if not all(np.isfinite(v).all() for v in trace.values()):
            raise FloatingPointError("Nonfinite authority probe")
        if np.max(np.abs(trace["requested_residual"][trace["active"]])) > .080001:
            raise ValueError("Actual total residual exceeded the original limit")
        row = dict(candidate=len(records),delta_rad=np.asarray(delta).tolist(),**score_trace(trace))
        records.append(row)
        with (args.output/"candidates.jsonl").open("a") as stream:
            stream.write(json.dumps(row)+"\n")
        if row["cost"] < best[0]:
            best[:] = [row["cost"],np.asarray(delta).copy()]
            write_json(args.output/"best_short.json",row)
            print("BEST",json.dumps(row),flush=True)
        return row["cost"]
    objective(zero)
    differential_evolution(objective,[(-.08,.08)]*17, maxiter=args.iterations,
        popsize=3,seed=142205,polish=False,tol=0,x0=zero)
    finals = []
    for label,delta in (("zero",zero),("searched",best[1])):
        trace = jax.device_get(full(state,jp.asarray(delta/.08,jp.float32)))
        np.savez_compressed(args.output/f"{label}_continuation.npz",**trace)
        result = score_trace(trace)
        valid = (trace["hold"] > 0) & trace["alive"] & trace["active"]
        starts = [s for s in range(3,64) if valid[s:s+40].all()]
        sustained = bool(starts and valid[starts[0]:].all() and not result["dirty"])
        lost = bool(starts and (prefix_rows[200]["hold"] <= 0 or not valid[:starts[0]].all()))
        finals.append(dict(label=label,**result,clean_sustained_post_event_success=sustained,
            clean_sustained_recovery=sustained and lost))
    write_csv(args.output/"final_counts.csv",finals)
    write_json(args.output/"summary.json",dict(status="completed",baseline_short=score_trace(baseline),
        candidates=len(records),finals=finals,native_restore_exact=True,
        search_active_steps=sum(r["active_steps"] for r in records),
        other_active_steps=201+2*int(np.sum(baseline["active"]))+int(np.sum(interleaved["active"]))
            +sum(r["active_steps"] for r in finals),
        ppo_updates=0, scope="Selected-state bounded search; not trained policy performance"))
    print("DONE",json.dumps(finals),flush=True)


if __name__ == "__main__":
    main()
