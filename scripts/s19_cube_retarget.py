"""Collect paired physical recovery labels for HIC20-to-Orca cube references."""

from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
import time

# Adds the in-tree MuJoCo Playground to the import path.
from run_orca_suite_job import MODEL, REFERENCE

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from orca_suite_env import BENCHMARKS
from prepare_hic_orca_object import digest
from s19_fixed_tasks import NUMERICAL_TASKS, PAD_TASKS, TASKS, fixed_env


CAPS = (0., .01, .04, .08)
GAINS = ((.5, .8, .5, .5), (.12, .35, 1.4, 1.4))
CANDIDATES = (
    (0., 0., 0.), (-.25, 0., 0.), (.25, 0., 0.),
    (0., -.04, 0.), (0., 0., .04), (0., -.04, .04), (0., .04, .04),
    (-.25, -.04, .04), (.25, -.04, .04),
)
PUSH = 200
RECOVERY_END = 244
EPISODE = 800


def pad_axes(env, packet):
    """Convert object-normal and lateral pad motion into this Orca's joint axes."""
    model = env.mj_model
    data = mujoco.MjData(model)
    joints = model.actuator_trnid[:, 0]
    data.qpos[model.jnt_qposadr[joints]] = packet['ctrl'][-1]
    data.qpos[np.asarray(env._cube_qids)] = np.r_[packet['object_position'], packet['object_quaternion']]
    mujoco.mj_forward(model, data)
    shape = model.geom('cube').id
    cylinder = model.geom('cube').type == mujoco.mjtGeom.mjGEOM_CYLINDER
    rotation = (data.geom_xmat[shape].reshape(3, 3) if cylinder
                else packet['object_to_world_rotation'])
    center = data.geom_xpos[shape] if cylinder else packet['object_position']
    jac = np.zeros((3, model.nv))
    world_jacs, inward = [], []
    for geom in env._tip_gids:
        mujoco.mj_jacGeom(model, data, jac, None, int(geom))
        world_jacs.append(jac[:, model.jnt_dofadr[joints]].copy())
        offset = rotation.T @ (data.geom_xpos[geom] - center)
        if cylinder:
            direction = -np.r_[offset[:2], 0.]
        else:
            half_extents = model.geom_size[shape] if getattr(env, 'shape', '') == 'cuboid' else (
                packet['object_extents_m'] / 2)
            direction = np.clip(offset, -half_extents, half_extents) - offset
            if np.linalg.norm(direction) < 1e-8:
                face = int(np.argmin(half_extents - np.abs(offset)))
                direction[face] = -1. if offset[face] >= 0. else 1.
        if np.linalg.norm(direction) < 1e-8:
            raise ValueError('Cannot resolve object-normal pad direction')
        inward.append(rotation @ direction / np.linalg.norm(direction))
    world_jacs = np.stack(world_jacs)
    normals = np.einsum('fp,fpj->fj', inward, world_jacs)
    normals[:, 0] = 0.
    shifts = normals.T @ np.linalg.inv(normals @ normals.T + .00015*np.eye(len(normals)))
    thumb, opposition = shifts[:, 0], shifts[:, 1:].sum(axis=1)
    cartesian = world_jacs.reshape(-1, model.nu)
    cartesian[:, 0] = 0.
    lateral = np.linalg.solve(cartesian.T @ cartesian + .001*np.eye(model.nu), cartesian.T)
    x = lateral @ np.tile((1., 0., 0.), len(normals))
    y = lateral @ np.tile((0., 1., 0.), len(normals))
    axes = np.stack((thumb, opposition, x, y))
    return axes / np.maximum(np.abs(axes).max(axis=1, keepdims=True), 1e-8)


def candidate_references(env, path=REFERENCE, *, early_cube=False):
    with np.load(path, allow_pickle=False) as archive:
        packet = dict(archive)
    if early_cube:
        geom = env.mj_model.geom('cube')
        if geom.type.item() != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError('The historical early cube retarget requires a box')
        np.testing.assert_allclose(geom.size, [.018]*3, rtol=0, atol=1e-8)
        packet.update(initial_ctrl=np.asarray(env._config.initial_ctrl), object_position=np.asarray(env._spawn_pos),
                      object_quaternion=np.array([1., 0., 0., 0.]), object_to_world_rotation=np.eye(3),
                      object_extents_m=2*geom.size)
    axes = pad_axes(env, packet)
    times = packet['time']
    low, high = np.asarray(env.mj_model.actuator_ctrlrange).T
    sample = (np.arange(EPISODE)+1)*env.dt
    thumb = np.array([env.mj_model.actuator(i).name.startswith('right_t-') for i in range(env.action_size)])
    if not thumb.any():
        raise ValueError('Thumb actuator names do not match the Orca model')
    refs = []
    for delay, thumb_offset, opposing_offset in CANDIDATES:
        time_by_joint = sample[:, None] - np.where(thumb, delay, 0.)
        target = np.stack([np.interp(time_by_joint[:, j], times, ctrl)
                           for j, ctrl in enumerate(packet['ctrl'].T)], axis=1)
        # Ramping the offset preserves the physical reset and early approach.
        ramp = np.clip(sample / times[-1], 0., 1.)[:, None]
        target = np.clip(target + ramp*(thumb_offset*axes[0] + opposing_offset*axes[1]), low, high)
        slew = env._config.max_ctrl_delta
        previous = np.asarray(packet['initial_ctrl'])
        reference = []
        for desired in target:
            previous = np.clip(desired, previous-slew, previous+slew)
            reference.append(previous)
        refs.append(reference)
    return np.asarray(refs, np.float32), axes.astype(np.float32), packet


def labeler(env, *, strict_pad=False, early_cube=False, vertical=False, matched_drift_m=None,
            push_tick=PUSH, recovery_end=RECOVERY_END, diagnostics=False, split_compilation=False):
    """Reuse the same audited MuJoCo state for all branches of one candidate."""
    feedback_configs = [(0., GAINS[0]), *product(CAPS[1:], GAINS)]
    caps, gains = map(jp.asarray, zip(*feedback_configs))

    def start(key):
        state = env.reset(key)
        push_direction = state.info['push_direction']
        if vertical:
            push_direction = jp.array([0., 0., jp.where(push_direction[0] >= 0., 1., -1.)])
        return state.replace(info=dict(state.info, push_direction=jp.zeros(3))), push_direction

    def advance(state, base, residual):
        state = env.step(state, env.ctrl_to_action(base + residual))
        m = state.metrics
        stable = m['pad_hold_sec'] > 0 if strict_pad else m['stable'] > 0
        forbidden = m['forbidden_contact'] if early_cube else m['substep_forbidden']
        penetrated = False if early_cube else m['substep_penetration'] > .003
        flags = jp.array([stable, (m['released'] > 0) & (forbidden > 0),
                          (m['released'] > 0) & penetrated, state.done > 0])
        return state, flags

    def nominal(state, base):
        nxt, flags = advance(state, base, jp.zeros(env.action_size))
        return nxt, (flags, env._cube_pos(nxt.data))

    def feedback(snapshot, reference, axes, push_direction, push_scale, no_push, ready, prefix_bad):
        anchor = env._cube_pos(snapshot.data)
        snapshot = snapshot.replace(info=dict(snapshot.info, push_direction=push_scale * push_direction))

        def branch(cap, gain):
            def recover(carry, base):
                current, active = carry
                drift = env._cube_pos(current.data) - anchor
                velocity = env._cube_vel(current.data)
                speed = jp.linalg.norm(velocity if vertical else velocity[:2])
                distance = jp.linalg.norm(drift if vertical else drift[:2])
                active |= (speed >= .025) | (distance >= .003)
                lateral = jp.clip(65*drift[:2] + 3*velocity[:2], -1., 1.)
                press = jp.clip(100*distance + 4*speed, 0., 1.)
                features = jp.array([press, press, lateral[0], lateral[1]])
                requested = jp.clip((gain*features) @ axes * .08, -cap, cap) * active
                nxt, flags = advance(current, base, requested)
                return (nxt, active), (flags, jp.max(jp.abs(requested)), nxt.info['applied_push'],
                                       env._cube_pos(nxt.data))

            (last, _), (flags, magnitude, push, position) = jax.lax.scan(
                recover, (snapshot, jp.bool_(False)), reference)
            applied = jp.sum(jp.linalg.norm(push, axis=1)) * env.dt
            max_departure = jp.max(jp.linalg.norm(position[-20:]-no_push[-20:], axis=1))
            final_offset = jp.linalg.norm(env._cube_pos(last.data)-anchor)
            close = (final_offset <= .014 if matched_drift_m is None
                     else max_departure <= matched_drift_m)
            contact_success = (ready & ~prefix_bad & (applied > 0) & ~jp.any(flags[:, 1:]) &
                               jp.all(flags[-20:, 0]))
            success = contact_success & close
            if diagnostics:
                return jnp_values(success, jp.max(magnitude), applied, max_departure, contact_success, final_offset)
            return jnp_values(success, jp.max(magnitude), applied, max_departure)

        return jax.vmap(branch)(caps, gains)

    def one(ref, axes, key, push_scale):
        state, push_direction = start(key)
        snapshot, (prefix, _) = jax.lax.scan(nominal, state, ref[:push_tick])
        delivered, (tail, no_push_position) = jax.lax.scan(nominal, snapshot, ref[push_tick:])
        nominal_bad = jp.any(jp.concatenate((prefix, tail))[:, 3 if early_cube else 1:])
        best = delivered.metrics['best_pad_hold_sec' if strict_pad else 'best_hold_sec']
        nominal_success = (best >= 30.) & tail[-1, 0] & ~nominal_bad
        prefix_bad = jp.any(prefix[:, 3 if early_cube else 1:])
        ready = jp.all(prefix[-4:, 0])
        trials = feedback(snapshot, ref[push_tick:recovery_end], axes, push_direction, push_scale,
                          no_push_position[:recovery_end-push_tick], ready, prefix_bad)
        return nominal_success, ready, trials

    if split_compilation:
        if not strict_pad or early_cube or push_tick != PUSH or recovery_end != RECOVERY_END:
            raise ValueError('Split compilation supports the registered pad episode timings')
        start_one = jax.jit(start)
        nominal_block = jax.jit(lambda state, ref: jax.lax.scan(nominal, state, ref))
        feedback_block = jax.jit(feedback)

        def single_reset(ref, axes, keys, push_scale):
            if len(keys) != 1 or len(ref) != EPISODE:
                raise ValueError('Split compilation requires one reset and a full label episode')
            state, direction = start_one(keys[0])
            snapshot, (prefix, _) = nominal_block(state, ref[:push_tick])
            prefix = np.asarray(prefix)
            ready = bool(prefix[-4:, 0].all())
            prefix_bad = bool(prefix[:, 1:].any())
            delivered = snapshot
            invalid = prefix_bad
            for tick in range(push_tick, EPISODE, push_tick):
                delivered, (tail, positions) = nominal_block(delivered, ref[tick:tick+push_tick])
                if tick == push_tick:
                    no_push = positions[:recovery_end-push_tick]
                tail = np.asarray(tail)
                invalid |= bool(tail[:, 1:].any())
            success = bool(float(delivered.metrics['best_pad_hold_sec']) >= 30. and tail[-1, 0] and not invalid)
            trials = feedback_block(snapshot, ref[push_tick:recovery_end], axes, direction, push_scale,
                                    no_push, ready, prefix_bad)
            return np.asarray([success]), np.asarray([ready]), np.asarray(trials)[None]

        return single_reset

    return jax.jit(jax.vmap(one, in_axes=(None, None, 0, None)))


def jnp_values(*values):
    return jp.stack([jp.asarray(value, jp.float32) for value in values])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', choices=tuple(TASKS), default='cube')
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--reference', type=Path, default=REFERENCE)
    parser.add_argument('--benchmarks', nargs='+', choices=tuple(BENCHMARKS),
                        default=['B0_nominal', 'B1_position', 'B2_yaw', 'B3_friction', 'B4_mass'])
    parser.add_argument('--seed-start', type=int, default=64200)
    parser.add_argument('--count', type=int, default=12)
    parser.add_argument('--candidates', type=int, nargs='+', choices=range(len(CANDIDATES)),
                        default=list(range(len(CANDIDATES))))
    parser.add_argument('--force', type=float, nargs='+', default=[.15, .30])
    parser.add_argument('--vertical', action='store_true')
    parser.add_argument('--matched-drift-mm', type=float,
                        help='Bound sustained deviation from the paired no-push trajectory in mm')
    parser.add_argument('--resume', action='store_true', help='Resume with the same paired label protocol')
    parser.add_argument('--split-compilation', action='store_true',
                        help='Compile the S05 nominal and recovery blocks separately per initial state')
    args = parser.parse_args()
    if args.count <= 0 or any(not np.isfinite(f) or f <= 0 for f in args.force):
        parser.error('Need positive seed count and finite, positive force magnitudes.')
    if args.matched_drift_mm is not None and (not np.isfinite(args.matched_drift_mm) or args.matched_drift_mm <= 0):
        parser.error('Matched drift must be finite and positive.')
    if args.split_compilation and args.task != 'S05':
        parser.error('Split compilation has been validated for the S05 pad task')
    started = time.monotonic()
    seeds = list(range(args.seed_start, args.seed_start+args.count))
    keys = jax.vmap(jax.random.PRNGKey)(jp.asarray(seeds))
    protocol = dict(task=args.task, model=str(args.model), reference=str(args.reference),
                    benchmarks=args.benchmarks, seeds=seeds, candidate_ids=args.candidates,
                    candidates=CANDIDATES, force_n=args.force, cap_rad=CAPS, gains=GAINS,
                    vertical=args.vertical, matched_drift_mm=args.matched_drift_mm, push_tick=PUSH,
                    recovery_end_tick=RECOVERY_END, trial_fields=['success', 'requested_rad', 'impulse_ns',
                                                                  'max_matched_departure_m'],
                    model_sha256=digest(args.model), reference_sha256=digest(args.reference),
                    collector_sha256=digest(Path(__file__)))
    manifest = args.output/'protocol.json'
    data_path = args.output/'labels.jsonl'
    expected_keys = list(product(args.benchmarks, args.candidates, args.force, seeds))
    if len(expected_keys) != len(set(expected_keys)):
        parser.error('The label panel must have unique conditions, candidates, forces and seeds')
    cap_grid = np.repeat(CAPS, [1, 2, 2, 2])
    rows = []
    if args.resume:
        saved = json.loads(manifest.read_text())
        for key, value in json.loads(json.dumps(protocol)).items():
            if key != 'collector_sha256' and saved.get(key) != value:
                raise ValueError(f'Label protocol differs at {key}')
        if data_path.exists():
            rows = [json.loads(line) for line in data_path.read_text().splitlines()]
        found = [(r['benchmark'], r['candidate'], r['force_n'], r['seed']) for r in rows]
        if found != expected_keys[:len(found)] or len(found) % len(seeds):
            raise ValueError('Stored labels do not form a complete prefix of the paired panel')
        for row in rows:
            trials = np.asarray(row['trials'])
            if trials.shape != (len(cap_grid), len(protocol['trial_fields'])) or not np.isfinite(trials).all():
                raise ValueError('Stored branch outcomes violate the label protocol')
            passed = trials[:, 0] > 0
            cap = float(cap_grid[passed].min()) if passed.any() else None
            if row['minimum_successful_tested_cap_rad'] != cap:
                raise ValueError('Stored recovery cap does not match the branch outcomes')
        if len(rows) == len(expected_keys) and (args.output/'complete.json').is_file():
            completed = json.loads((args.output/'complete.json').read_text())
            if completed['labels'] != len(rows):
                raise ValueError('Stored completion does not match label count')
            return
        if saved['collector_sha256'] != protocol['collector_sha256'] or args.split_compilation:
            continuation = args.output/'resume_collector.json'
            continuation.write_text(json.dumps(dict(original_sha256=saved['collector_sha256'],
                resumed_sha256=protocol['collector_sha256'], split_compilation=args.split_compilation), indent=2)+'\n')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        manifest.write_text(json.dumps(protocol, indent=2) + '\n')
    if args.split_compilation:
        execution = dict(reset_batch_size=1, nominal_compile_block_ticks=PUSH,
                         recovery_compile_block_ticks=RECOVERY_END-PUSH,
                         collector_sha256=protocol['collector_sha256'])
        (args.output/'split_compilation.json').write_text(json.dumps(execution, indent=2)+'\n')
    done = {key[:3] for key in expected_keys[:len(rows)]}
    for benchmark in args.benchmarks:
        missing = [(candidate, force) for candidate, force in product(args.candidates, args.force)
                   if (benchmark, candidate, force) not in done]
        if not missing:
            continue
        evidence_root = args.output/'numerical_evidence'/benchmark if args.task in NUMERICAL_TASKS else None
        env = fixed_env(args.task, args.model, 'pure', args.reference, benchmark, audit=True,
                        numerical_evidence=evidence_root)
        env.settings['push_force'] = .15
        early_cube = args.task == 'early_cube'
        refs, axes, _ = candidate_references(env, args.reference, early_cube=early_cube)
        template = fixed_env(args.task, args.model, 'residual', args.reference, benchmark)
        np.testing.assert_array_equal(refs[0], np.asarray(template.reference_ctrl))
        del template
        drift = None if args.matched_drift_mm is None else args.matched_drift_mm/1000
        evaluate = labeler(env, strict_pad=args.task in PAD_TASKS, early_cube=early_cube,
                           vertical=args.vertical, matched_drift_m=drift,
                           split_compilation=args.split_compilation)
        for candidate, force in missing:
            if evidence_root is not None:
                evidence = evidence_root/f'candidate_{candidate}_force_{force:g}'
                env.native.evidence_dir = evidence
                env.native.events.clear()
            if early_cube or args.split_compilation:
                parts = [jax.device_get(evaluate(refs[candidate], axes, key[None], force/.15))
                         for key in keys]
                nominal, ready, values = map(np.concatenate, zip(*parts))
            else:
                nominal, ready, values = jax.device_get(evaluate(refs[candidate], axes, keys, force/.15))
            if not np.isfinite(values).all():
                raise FloatingPointError('Nonfinite label values')
            events_by_seed = {}
            if evidence_root is not None and env.native.events:
                for event in env.native.events:
                    index = event['batch_index'][0]
                    event['seed'] = seeds[index]
                    events_by_seed.setdefault(seeds[index], []).append(event['state_file'])
                (evidence/'events.json').write_text(json.dumps(env.native.events, indent=2)+'\n')
            current = []
            for index, seed in enumerate(seeds):
                trials = values[index]
                passed = trials[:, 0] > 0
                min_cap = float(cap_grid[passed].min()) if passed.any() else None
                row = dict(benchmark=benchmark, seed=seed, candidate=candidate, force_n=force,
                           nominal=bool(nominal[index]), ready=bool(ready[index]),
                           minimum_successful_tested_cap_rad=min_cap, trials=trials.tolist())
                if seed in events_by_seed:
                    row['numerical_event_files'] = [str((evidence/file).relative_to(args.output))
                                                    for file in events_by_seed[seed]]
                current.append(row)
            rows.extend(current)
            temporary = data_path.with_suffix('.tmp')
            temporary.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            temporary.replace(data_path)
            print(benchmark, candidate, force, 'nominal', int(nominal.sum()), 'ready', int(ready.sum()),
                  'recoverable', sum(row['minimum_successful_tested_cap_rad'] is not None for row in current),
                  flush=True)
    # Count scheduled control slots once per shared prefix. The guarded
    # cylinder evaluator can stop integration early after physical termination.
    steps_per_row = EPISODE + len(cap_grid)*(RECOVERY_END-PUSH)
    complete = dict(labels=len(rows), simulator_control_steps=len(rows)*steps_per_row,
                    evaluation_seconds=time.monotonic()-started)
    if args.task in NUMERICAL_TASKS:
        complete['control_step_count_kind'] = 'scheduled upper bound'
        complete['labels_with_numerical_events'] = sum('numerical_event_files' in row for row in rows)
    (args.output / 'complete.json').write_text(json.dumps(complete, indent=2) + '\n')


if __name__ == '__main__':
    main()
