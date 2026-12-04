"""Paired, physically bounded recovery labels for the archived Aero-Hand cube."""

from argparse import ArgumentParser
from hashlib import sha256
from inspect import getsourcefile
import json
from pathlib import Path
from typing import NamedTuple

from probe_s19_aero_prior import BASE, ConfigDict, jax, jp, np, registry


# (phase advance in seconds, geometry blend, primary flexion bias in radians).
CANDIDATES = (
    (0., 0., 0.),
    (.20, 0., 0.),
    (-.20, 0., 0.),
    (0., .50, 0.),
    (0., .90, 0.),
    (.20, .90, 0.),
    (0., .90, .08),
    (0., .90, -.08),
    (0., .90, .16),
)
CAPS = (0., .025, .05, .10)
GAINS = (.5, 1.)
AXES = ("hw_thumb_rot", "hw_thumb_flex", "hw_index", "hw_middle", "hw_ring", "hw_pinky")


class SegmentResult(NamedTuple):
    ticks: int
    longest_hold: int
    first_success: int
    impulse: float
    max_drift: float
    ready: bool
    short_hold: bool
    nonfinite: bool


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def candidates(source, dt, default, low, high):
    """Preserve the video motion and optionally bias opposition and spare fingers."""
    times = np.arange(len(source), dtype=float)*dt
    result = [source.copy()]
    for advance, blend, preload in CANDIDATES[1:]:
        ctrl = np.stack([np.interp(times + advance, times, col) for col in source.T], axis=-1)
        spare = [0, 4, 5]
        ctrl[:, spare] += blend * (default[spare] - np.median(ctrl[:, spare], axis=0))
        ctrl[:, 1:4] += blend * (default[1:4] - np.median(ctrl[:, 1:4], axis=0)) + preload
        result.append(np.clip(ctrl, low, high).astype(source.dtype))
    return np.stack(result)


def make_rollout(env):
    correction_scale = env._residual_prior_residual_scale * jp.asarray(env._config.action_scale)
    primary = jp.array([0., 1., 1., 1., 0., 0.])
    max_action = float(env._config.stability_config.max_abs_action)
    short_ticks = round(1.0/env.dt)
    pulse_ticks = round(.20/env.dt)
    ready_ticks = round(.20/env.dt)

    def ready(state):
        return ((state.done == 0.) & (state.info["stable_hold_steps"] >= ready_ticks)
                & (state.metrics["diagnostic/three_finger_contact"] > 0.)
                & (state.data.mocap_pos[env._support_mocap_id, 2] < -1.))

    @jax.jit
    def segment(state, reference, horizon, stop_at_ready, force, cap, gain):
        initial_pos = env.get_cube_position(state.data)

        def keep_running(carry):
            item, ticks, *_ = carry
            return (ticks < horizon) & (item.done == 0.) & ~(stop_at_ready & ready(item))

        def advance(carry):
            item, ticks, longest, first_success, applied_impulse, prior_displacement = carry
            pos = env.get_cube_position(item.data)
            displacement = jp.linalg.norm(pos-initial_pos)
            velocity = jp.linalg.norm(env.get_cube_linvel(item.data))
            pressure = jp.clip(gain*(displacement/.004 + velocity/.060), 0., 1.)
            action = jp.minimum(primary*cap*pressure/correction_scale, max_action)
            extra_force = jp.array([jp.where(ticks < pulse_ticks, force, 0.), 0., 0.])
            frame = reference[item.info["prior_step"]]
            item = env.step(item, action, reference_frame=frame, additional_cube_force=extra_force)
            applied_force = item.data.xfrc_applied[env._cube_body_id, 0]
            success = item.metrics["diagnostic/success"] > 0.
            first_success = jp.where((first_success < 0) & success, ticks+1, first_success)
            return (item, ticks+1, jp.maximum(longest, item.info["stable_hold_steps"]),
                    first_success, applied_impulse + applied_force*env.dt,
                    jp.maximum(displacement, prior_displacement))

        final, ticks, longest, first_success, impulse, max_drift = jax.lax.while_loop(
            keep_running, advance, (state, 0, 0, -1, jp.float32(0), jp.float32(0)))
        max_drift = jp.maximum(max_drift, jp.linalg.norm(env.get_cube_position(final.data)-initial_pos))
        short_hold = ((ticks == short_ticks) & (final.done == 0.)
                      & (final.info["stable_hold_steps"] >= short_ticks)
                      & (final.metrics["diagnostic/three_finger_contact"] > 0.)
                      & (max_drift <= .014))
        return final, SegmentResult(ticks, longest, first_success, impulse, max_drift, ready(final),
                                    short_hold, final.metrics["diagnostic/nonfinite_state"])

    return jax.jit(env.reset), segment, short_ticks


def measure(reset, segment, short_ticks, episode, reference, seed, forces):
    initial = reset(jax.random.PRNGKey(seed))
    zero = np.float32(0.)
    anchor, raw = segment(initial, reference, episode, True, zero, zero, zero)
    initial_stats = jax.device_get(raw)
    prefix = int(initial_stats.ticks)
    first = int(initial_stats.first_success)
    result = dict(prefix_steps=prefix, eligible=bool(initial_stats.ready), nominal=False,
                  peak_nominal_hold_steps=int(initial_stats.longest_hold),
                  first_full_success_step=first if first >= 0 else None,
                  nominal_full_steps=prefix, nominal_full_success=first >= 0,
                  nominal_full_nonfinite=bool(initial_stats.nonfinite), simulation_steps=prefix,
                  branches=[])
    if not initial_stats.ready:
        return [dict(result, force_n=f, minimum_successful_tested_cap_rad=None) for f in forces]

    _, raw = segment(anchor, reference, episode-prefix, False, zero, zero, zero)
    nominal = jax.device_get(raw)
    if first < 0 and nominal.first_success >= 0:
        first = prefix + int(nominal.first_success)
    full_steps = prefix + int(nominal.ticks)
    result.update(nominal_full_steps=full_steps, nominal_full_success=first >= 0,
                  first_full_success_step=first if first >= 0 else None,
                  nominal_full_nonfinite=bool(initial_stats.nonfinite or nominal.nonfinite),
                  peak_nominal_hold_steps=max(result["peak_nominal_hold_steps"], int(nominal.longest_hold)),
                  simulation_steps=full_steps)
    if episode-prefix < short_ticks:
        return [dict(result, force_n=f, minimum_successful_tested_cap_rad=None) for f in forces]
    _, raw = segment(anchor, reference, short_ticks, False, zero, zero, zero)
    stats = jax.device_get(raw)
    result.update(nominal=bool(stats.short_hold), simulation_steps=full_steps+int(stats.ticks))
    rows = []
    for force in forces:
        trial_steps = 0
        branches = []
        for cap in CAPS:
            for gain in GAINS if cap else (0.,):
                _, raw = segment(anchor, reference, short_ticks, False, np.float32(force),
                                 np.float32(cap), np.float32(gain))
                stats = jax.device_get(raw)
                trial_steps += int(stats.ticks)
                branches.append(dict(cap_rad=cap, gain=gain, passed=bool(stats.short_hold),
                                     steps=int(stats.ticks), net_impulse_x_ns=float(stats.impulse),
                                     peak_drift_m=float(stats.max_drift), nonfinite=bool(stats.nonfinite)))
        successful = [branch["cap_rad"] for branch in branches if branch["passed"]]
        rows.append(dict(result, force_n=force, branches=branches, branch_steps=trial_steps,
                         minimum_successful_tested_cap_rad=min(successful, default=None)))
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--environment", choices=(BASE, BASE+"AeroDirect"), required=True)
    for option in ("config", "prior", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--forces", type=float, nargs="+", default=(.10, -.10, .18, -.18))
    parser.add_argument("--candidate", type=int, nargs="+", choices=range(len(CANDIDATES)),
                        default=tuple(range(len(CANDIDATES))))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for name in ("seeds", "forces", "candidate"):
        values = getattr(args, name)
        if len(set(values)) != len(values) or not all(np.isfinite(values)):
            parser.error(f"{name} must be finite and unique")
    config = ConfigDict(json.loads(args.config.read_text()))
    config.residual_prior.dataset_path = str(args.prior.resolve())
    env = registry.load(args.environment, config=config)
    control_map = tuple(env.mj_model.actuator(i).name for i in range(env.action_size))
    if control_map != AXES or not env._residual_prior_enabled or env._support_mocap_id < 0:
        raise ValueError("The archive must bind the original Aero 6-axis hand, prior and support")
    with np.load(args.prior, allow_pickle=False) as dataset:
        original = dataset[config.residual_prior.ctrl_key]
    if not np.isfinite(original).all() or original.shape != (env._residual_prior_len, 6):
        raise ValueError("The archived reference must have six finite axes")
    np.testing.assert_array_equal(env._residual_prior_ctrl, original)
    bank = candidates(original, env.dt, np.asarray(env._default_ctrl),
                      np.asarray(env._ctrl_lowers), np.asarray(env._ctrl_uppers))
    episode = int(config.episode_length)
    if (env._residual_prior_residual_scale <= 0. or min(env._config.action_scale) <= 0.
            or any(not 0. < abs(value) <= config.perturbation_config.total_force_clip_n
                   for value in args.forces)):
        raise ValueError("Positive residual authority and bounded nonzero perturbations are required")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    protocol = dict(environment=args.environment, actuators=control_map, backend=jax.default_backend(),
                    config_sha256=digest(args.config), prior_sha256=digest(args.prior),
                    xml_sha256=digest(Path(env.xml_path)),
                    dynamics_sha256=digest(Path(getsourcefile(env.step))),
                    labeler_sha256=digest(Path(__file__)), candidate_specs=CANDIDATES,
                    candidates=args.candidate, seeds=args.seeds, forces_n=args.forces, caps_rad=CAPS,
                    gains=GAINS, episode_steps=episode, control_period_sec=env.dt,
                    hold_success_sec=float(config.reward_config.hold_success_sec),
                    short_hold_sec=1., short_hold_max_drift_m=.014, pulse_sec=.20, pulse_axis="world_x",
                    reference_loop=env._residual_prior_loop, online_ppo_steps=0)
    protocol_text = json.dumps(protocol, indent=2)+"\n"
    protocol_path = args.output/"protocol.json"
    controls_path = args.output/"candidates.npz"
    if protocol_path.exists():
        if protocol_path.read_text() != protocol_text:
            raise ValueError("Saved replay protocol differs from the requested run")
        with np.load(controls_path, allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["controls"], bank)
    else:
        np.savez_compressed(controls_path, controls=bank)
        protocol_path.write_text(protocol_text)
    cases = args.output/"cases"
    cases.mkdir(exist_ok=True)
    reset, segment, short_ticks = make_rollout(env)
    all_rows = []
    total_steps = 0
    for seed in args.seeds:
        for index in args.candidate:
            path = cases/f"{seed}_{index}.json"
            if path.exists():
                rows = json.loads(path.read_text())
            else:
                rows = measure(reset, segment, short_ticks, episode, jp.asarray(bank[index]),
                               seed, args.forces)
                rows = [dict(row, seed=seed, candidate=index) for row in rows]
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(rows, allow_nan=False)+"\n")
                temporary.replace(path)
                print(seed, index, rows[0]["prefix_steps"], rows[0]["nominal_full_success"],
                      [row["minimum_successful_tested_cap_rad"] for row in rows], flush=True)
            if [row["force_n"] for row in rows] != list(args.forces) or any(
                    (row["seed"], row["candidate"]) != (seed, index) for row in rows):
                raise ValueError(f"Saved case differs from the replay protocol: {path}")
            total_steps += rows[0]["simulation_steps"] + sum(r.get("branch_steps", 0) for r in rows)
            all_rows.extend(rows)
    (args.output/"labels.jsonl").write_text("".join(json.dumps(row)+"\n" for row in all_rows))
    report = dict(labels=len(all_rows), offline_physics_steps=total_steps, online_ppo_steps=0)
    (args.output/"complete.json").write_text(json.dumps(report, indent=2)+"\n")
    print("DONE", report, flush=True)


if __name__ == "__main__":
    main()
