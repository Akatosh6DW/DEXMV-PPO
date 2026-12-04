"""Test the learned reference rule on the actual DexMV-derived cylinder sequence."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import pickle

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from probe_s18_dexmv import CHECKPOINT, PARENT
from run_s14_job import event_metrics, make_env, runner
from s15_controllers import INITIALIZE
from s18_physics import CAPS, CANDIDATES, STUDY
from s18_study import FITS, METHODS, check_freeze, choose_from_features, csv_write, digest, fit_features, policy_weights
from probe_s17_ball import save_json


SEEDS = tuple(range(630000, 630008))
LEGACY_SEEDS = tuple(range(183000, 183004))
PUSH = 9.6


def candidates(env, path):
    """Perturb the true video command using signed radial contact displacements."""
    with np.load(path, allow_pickle=False) as data:
        if int(data["source_sequence"]) != 96:
            raise ValueError("Unexpected DexMV source sequence")
        reference = data["ctrl"]
        time = data["time"]
        center = data["object_position"]
        rotation = data["object_quaternion"]
    model = env.mj_model
    scratch = mujoco.MjData(model)
    joints = model.actuator_trnid[:, 0]
    dofs = model.jnt_dofadr[joints]
    scratch.qpos[model.jnt_qposadr[joints]] = reference[-1]
    scratch.qpos[np.asarray(env._cube_qids)] = np.r_[center, rotation]
    mujoco.mj_forward(model, scratch)
    shape = model.geom("cube").id
    axis = scratch.geom_xmat[shape].reshape(3, 3)[:, 2]
    jac = np.zeros((3, model.nv))
    normal = []
    for name in ("orca_thumb_tip_proxy_fit_02", "orca_index_tip_proxy_fit_03", "orca_middle_tip_proxy_fit_03"):
        pad = model.geom(name).id
        offset = scratch.geom_xpos[pad] - scratch.geom_xpos[shape]
        radial = offset - (offset @ axis) * axis
        inward = -radial / max(1e-8, np.linalg.norm(radial))
        mujoco.mj_jacGeom(model, scratch, jac, None, pad)
        row = inward @ jac[:, dofs]
        row[0] = 0.
        normal.append(row)
    normal = np.stack(normal)
    projection = normal.T @ np.linalg.inv(normal @ normal.T + .00015 * np.eye(3))
    axes = np.stack((projection[:, 0], projection[:, 1:].sum(axis=1)))
    axes /= np.maximum(1e-8, np.max(np.abs(axes), axis=1, keepdims=True))
    limits = np.asarray(model.actuator_ctrlrange.T)
    initial = np.asarray(env._config.initial_ctrl)
    targets = []
    for cad in CANDIDATES:
        shifted = reference + (time / time[-1])[:, None] * .08 * (np.array(cad) @ axes)
        clamped = np.clip(shifted, limits[0], limits[1])
        np.testing.assert_allclose(clamped[0], reference[0], atol=1e-6, rtol=0)
        replay_times = (np.arange(800)+1) * env.dt
        interp = np.stack([np.interp(replay_times, time, col) for col in clamped.T], axis=1)
        prev = initial.copy()
        slew = []
        for desired in interp:
            prev = np.clip(desired, prev - env._config.max_ctrl_delta, prev + env._config.max_ctrl_delta)
            slew.append(prev.copy())
        targets.append(slew)
    return np.array(targets, np.float32), axes


def evaluator(env, frozen, keys):
    net, _ = INITIALIZE(env, 0, .1)
    policy = runner.networks.make_inference_fn(net)(frozen, deterministic=True)

    def apply(ref, cap, scale, force):
        def episode(key):
            state = env.reset(key)
            state = state.replace(info=dict(state.info, push_direction=state.info["push_direction"] * force / PUSH))

            def step(carry, _):
                current, alive = carry
                tick = current.info["step"]
                base = ref[jp.minimum(tick, len(ref) - 1)]
                state = current.obs["state"].at[-28:-11].set(env.ctrl_to_action(base))
                action = policy(dict(current.obs, state=state), key)[0]
                limited = jp.clip(scale * action, -cap, cap)
                absolute = env.ctrl_to_action(base + limited)
                nxt = jax.lax.cond(alive, lambda s: env.step(s, absolute), lambda s: s, current)
                live = alive & (nxt.done == 0)
                m = nxt.metrics
                return (nxt, live), dict(active=alive, alive=live, hold=jp.where(live, m["pad_hold_sec"], 0),
                        broad_hold=m["hold_sec"], released=m["released"], pad_pair=m["pad_pair"],
                        substep_penetration=m["substep_penetration"], substep_forbidden=m["substep_forbidden"],
                        substep_force_peak=m["substep_force_peak"], cube_z=m["cube_z"],
                        spawn_z=nxt.info["cube_spawn_pos"][2],
                        requested_residual=jp.where(alive, limited, 0.),
                        realized_residual=jp.where(alive, nxt.data.ctrl - base, 0.),
                        applied_force=jp.where(alive, nxt.info["applied_push"], 0.))

            return jax.lax.scan(step, (state, jp.bool_(True)), None, length=800)[1]
        return jax.vmap(episode)(keys)

    return jax.jit(apply)


def choices(path, fit_seed):
    lock = json.loads((path / "rankers.json").read_bytes())
    result = []
    for cap in CAPS:
        row = dict(cap=cap, original=0, robust_fixed=lock["robust_fixed"])
        for mode in (*FITS, "phase_guard"):
            weights_name = "phase" if mode == "phase_guard" else mode
            file = path / f"{weights_name}_{fit_seed}.npz"
            if digest(file) != lock["weights"][file.name]["sha256"]:
                raise ValueError("Changed ranker weights")
            xx = np.stack([fit_features(c, cap, False, 0., 1., 1., 1, mode) for c in range(len(CANDIDATES))])
            row[mode] = choose_from_features(policy_weights(file), xx, mode)
        result.append(row)
    return result


def audit_trace(trace, seeds, force, cap):
    if not all(np.isfinite(values).all() for values in trace.values()):
        raise FloatingPointError("Nonfinite S07 rollout")
    _, rows = runner.summarize(trace, seeds)
    residual = np.max(np.abs(trace["requested_residual"]))
    if residual > cap + 1e-7:
        raise ValueError("Physical clamp overflow")
    if force:
        event_metrics(trace, rows, "push960")
        actual = np.linalg.norm(trace["applied_force"], axis=-1)
        for i, row in enumerate(rows):
            pre_alive = trace["active"][i, 200:204]
            applied = actual[i, 200:204]
            np.testing.assert_allclose(applied[pre_alive], force, rtol=1e-6)
            row["all_pulses_applied"] = bool(pre_alive.all())
            row["clean_sustained_post_event_success"] &= row["all_pulses_applied"]
    else:
        np.testing.assert_array_equal(trace["applied_force"], 0.)
    return rows, float(residual), float(np.max(np.abs(trace["realized_residual"])))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--rankers", type=Path, default=STUDY/"rankers")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    config = json.loads((PARENT/"run_config.json").read_bytes())
    inputs = Path(config["input"])
    model, reference = inputs/"model.xml", inputs/"reference.npz"
    if digest(model) != config["model_sha256"] or digest(reference) != config["reference_sha256"]:
        raise ValueError("Changed frozen DexMV input")
    env = make_env("S07", model, "pure", reference, condition="push960", pad_shaping=config["pad_shaping"],
                   height_weight=config["height_weight"])
    with CHECKPOINT.open("rb") as stream:
        control = pickle.load(stream)
    bank, axes = candidates(env, reference)
    if args.smoke:
        policies = []
        case_specs = [(0, 0., 0.), (0, .04, PUSH)]
        seeds = LEGACY_SEEDS
    else:
        check_freeze(args.rankers)
        policies = choices(args.rankers, 801)
        required = defaultdict(set)
        for row in policies:
            for method in METHODS:
                required[row[method]].add(row["cap"])
        case_specs = [(c, cap, force) for c in sorted(required)
                      for cap, force in [(0., 0.), (0., PUSH), *((cap, PUSH) for cap in sorted(required[c]))]]
        seeds = SEEDS
    protocol = dict(source_sequence=96, reference_sha256=digest(reference), model_sha256=digest(model),
                    checkpoint_sha256=digest(CHECKPOINT), seeds=seeds,
                    case_specs=case_specs, selection=policies, raw_scale=.04 if args.smoke else .08)
    path = args.output/"protocol.json"
    if args.resume:
        if json.loads(path.read_bytes()) != json.loads(json.dumps(protocol)):
            raise ValueError("Changed transfer protocol")
    else:
        args.output.mkdir(parents=True)
        np.savez_compressed(args.output/"candidate_commands.npz", ctrl=bank, geometry_axes=axes)
        save_json(path, protocol)
    run = None
    for c, cap, force in case_specs:
        filename = args.output/f"case_{c}_{cap:.2f}_{force:g}.json"
        if filename.exists():
            continue
        if run is None:
            run = evaluator(env, control, jax.vmap(jax.random.PRNGKey)(jp.asarray(seeds, jp.int32)))
        trace = jax.device_get(run(jp.asarray(bank[c]), jp.float32(cap), jp.float32(protocol["raw_scale"]),
                                   jp.float32(force)))
        episodes, max_requested, max_realized = audit_trace(trace, seeds, force, cap)
        summary = dict(candidate=c, cap=cap, force=force, n=len(seeds), nominal=sum(r["success30"] for r in episodes),
                       recovery=sum(r.get("clean_sustained_post_event_success", False) for r in episodes),
                       max_requested_rad=max_requested, max_realized_rad=max_realized)
        if args.smoke:
            folder = STUDY.parent/"P03_dexmv_s07"
            legacy = json.loads((folder/f"original_{'push960' if force else 'nominal'}_{cap:.2f}.json").read_bytes())
            assert [r["success30"] for r in legacy] == [r["success30"] for r in episodes]
            if force:
                assert [r["clean_sustained_post_event_success"] for r in legacy] == [r["clean_sustained_post_event_success"] for r in episodes]
        save_json(filename, dict(summary=summary, episodes=episodes))
        print(summary, flush=True)
    records = [json.loads((args.output/f"case_{c}_{cap:.2f}_{force:g}.json").read_bytes())["summary"]
               for c, cap, force in case_specs]
    csv_write(args.output/"metrics.csv", records)
    save_json(args.output/"complete.json", dict(cases=len(records), episodes=len(records)*len(seeds)))


if __name__ == "__main__":
    main()
