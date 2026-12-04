"""Repeat the five S11 feasibility probes with a recovery-ranked hand reference."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from s11_cap import CapPilot, OUT, REFERENCE, SOURCE
from s19_fixed_cap_scout import digest, read


PROBES = (
    ('P01_root_motion_retry1', 0.), ('P02_grip_phase', 1.), ('P02_grip_phase', 2.),
    ('P03_contact_fit', 0.), ('P04_grip_root_translation', 0.), ('P05_contact_preload', 2.),
)
TRAIN = (240010, 240011, 240012, 240013)
VALIDATE = (240020, 240021)
SCALES = (0., -.5, .5, 1.)
PULSES = (0, 2, 5)
PULSE_TICK = 45
PRE_OFFSET_RUNNER = '6e6ffb253f75147d118d7dc218573a6e058392fdd6afec0e4703523281e01574'


def save(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2)+'\n')
    temporary.replace(path)


def archive(name, grip):
    source = OUT/name
    summary = read(source/'summary.json')
    fit = read(source/'fit.json') if (source/'fit.json').is_file() else None
    hashes = summary.get('sources', {})
    model = SOURCE/'model.xml'
    if (summary['status'] != 'completed'
            or digest(model) != hashes.get(str(model), summary.get('source_model_sha256'))
            or digest(REFERENCE) != hashes.get(str(REFERENCE), summary.get('reference_sha256'))):
        raise ValueError(f'S11 inputs differ from the archived probe {name}')
    rows = [
        row for row in summary['episodes'] if fit is not None or row['grip_time'] == grip
    ]
    expected = {(moving, seed) for moving in (False, True)
                for seed in range(240000, 240000+summary['config']['count'])}
    if {(row['moving'], row['seed']) for row in rows} != expected or len(rows) != len(expected):
        raise ValueError(f'S11 cases differ from the archived probe {name}')
    return source, summary['config'], fit, rows


def simulator(moving, grip, config, fit):
    sim = CapPilot(moving=moving, grip_time=grip, twist_seconds=config.get('twist_seconds', 14.),
                   root_offset=fit.get('root_offset_m') if fit else None)
    if fit:
        original = np.asarray(sim.meta['initial_ctrl'])
        fitted = np.asarray(fit['ctrl'])
        sim.meta['initial_ctrl'] = fitted.tolist()
        gain = config.get('preload_gain', 0.)
        if gain:
            preload = np.clip(fitted+gain*(fitted-original), *sim.model.actuator_ctrlrange.T)
            sim.ref_time = np.array([0., grip])
            sim.ref_ctrl = np.stack([fitted, preload])
        else:
            sim.ref_ctrl[:] = fitted
    return sim


def evaluate(moving, grip, config, fit, adjustment, seed, scale, pulse=0):
    sim = simulator(moving, grip, config, fit)
    sim.reset(seed)
    initial = sim.data.qpos.copy()
    reference = np.clip(sim.ref_ctrl+scale*adjustment, *sim.model.actuator_ctrlrange.T) if scale else sim.ref_ctrl
    thumb = np.array([sim.model.actuator(j).name.startswith('right_t-') for j in range(sim.model.nu)])
    if np.count_nonzero(thumb) != 4:
        raise ValueError('S11 reference pulse requires the four archived thumb actuators')
    weakened = reference.copy()
    weakened[:, thumb] -= adjustment[thumb]
    weakened = np.clip(weakened, *sim.model.actuator_ctrlrange.T)
    rows = []
    for tick in range(round(sim.duration/sim.dt)):
        sim.ref_ctrl = weakened if PULSE_TICK <= tick < PULSE_TICK+pulse else reference
        row = sim.step()
        rows.append(row)
        if row['floor_contact'] or row['peak_force_n'] > 100:
            break
    trace = {field: np.asarray([row[field] for row in rows]) for field in rows[0]}
    terminal = rows[-1]
    peak = float(np.rad2deg(trace['angle'].max()))
    final = float(np.rad2deg(terminal['angle']))
    strict = sim.max_force <= 30. and sim.max_depth <= .003 and sim.initial_depth <= .001 and not sim.ever_bad
    turned = strict and len(rows) == round(sim.duration/sim.dt) and final >= 180. and final >= .65*peak
    outcome = dict(seed=seed, moving=moving, success=terminal['success'], released=terminal['released'],
                   max_degrees=peak, final_degrees=final, max_lift_m=float(trace['lift'].max()),
                   final_lift_m=terminal['lift'], final_hold_sec=terminal['hold_sec'],
                   best_hold_sec=sim.best_hold*sim.dt, max_depth_m=sim.max_depth, peak_force_n=sim.max_force,
                   duration_sec=terminal['time'], controls=len(rows), turned_phase=bool(turned))
    return initial, outcome, trace


def verify_original(source, expected, actual, trace):
    if expected.get('trace'):
        archive_file = source/expected['trace']
    else:
        group = 'moving' if expected['moving'] else 'fixed'
        archive_file = source/group/f"seed{expected['seed']}.npz"
    with np.load(archive_file, allow_pickle=False) as archived:
        for field in ('qpos', 'ctrl', 'angle', 'lift', 'success', 'released'):
            np.testing.assert_allclose(trace[field], archived[field], rtol=0, atol=1e-7,
                                       err_msg=f'Original S11 replay changed at {archive_file}:{field}')
    for field in ('success', 'released', 'final_hold_sec', 'duration_sec'):
        if actual[field] != expected[field]:
            raise ValueError(f'S11 archived outcome changed at {archive_file}:{field}')


def collect(output, config, fit, grip, adjustment):
    labels = []
    for candidate, scale in enumerate(SCALES):
        for pulse in PULSES:
            path = output/f'candidate_{candidate}_pulse_{pulse}.json'
            seeds = list((*TRAIN, *VALIDATE))
            if not path.is_file():
                rows = [evaluate(True, grip, config, fit, adjustment, seed, scale, pulse)[1] for seed in seeds]
                save(path, rows)
            rows = read(path)
            if [row['seed'] for row in rows] != seeds:
                raise ValueError(f'S11 label cases changed at {path}')
            labels.extend(dict(row, candidate=candidate, pulse=pulse) for row in rows)
            print(output.name, 'candidate', candidate, 'pulse', pulse, 'labels', len(labels), flush=True)
    return labels


def learn(output, labels):
    import torch
    from s19_ranker import fit_binary, score

    data = {(r['candidate'], r['seed'], r['pulse']): r['turned_phase'] for r in labels}
    features = [[scale, abs(scale)] for scale in SCALES]
    targets = [[data[candidate, seed, pulse] for pulse in PULSES]
               for candidate in range(len(SCALES)) for seed in TRAIN]
    methods = {}
    for mode in ('nominal', 'recovery'):
        net, loss = fit_binary([item for item in features for _ in TRAIN], targets, 731, 100, mode)
        with torch.no_grad():
            probabilities = torch.sigmoid(net(torch.tensor(features, dtype=torch.float32))).numpy()
        selected = 0 if not np.any(targets) else int(score(probabilities, mode).argmax())
        np.savez_compressed(output/f'{mode}_network.npz',
                            **{key: value.numpy() for key, value in net.state_dict().items()})
        methods[mode] = dict(candidate=selected, scale=SCALES[selected], loss=loss,
                             validation=[sum(data[selected, seed, pulse] for seed in VALIDATE) for pulse in PULSES],
                             informative_labels=bool(np.any(targets)))
    return methods


def completed_pairs(output, lock, historical, source):
    report = read(output/'complete.json')
    cases = report['pairs']
    if report['protocol'] != lock or len(cases) != len(historical):
        raise ValueError(f'Finished S11 probe changed at {output}')
    for expected, case in zip(historical, cases, strict=True):
        moving, seed = expected['moving'], expected['seed']
        stem = f"{'moving' if moving else 'fixed'}_{seed}"
        initial = None
        for arm in ('original', 'recovery'):
            path = output/f'{stem}_{arm}.npz'
            if (digest(path) != case[f'{arm}_trace_sha256']
                    or case[arm]['seed'] != seed or case[arm]['moving'] != moving):
                raise ValueError(f'S11 completed trace differs from its archived case at {path}')
            with np.load(path, allow_pickle=False) as trace:
                if arm == 'original':
                    initial = trace['initial_qpos']
                    verify_original(source, expected, case[arm], trace)
                else:
                    np.testing.assert_array_equal(initial, trace['initial_qpos'])
                    for field in ('success', 'released'):
                        if bool(trace[field][-1]) != case[arm][field]:
                            raise ValueError(f'S11 completed score differs from its trace at {path}')
    return cases


def run(output, name, grip, smoke=False):
    source, config, fit, historical = archive(name, grip)
    output.mkdir(parents=True, exist_ok=True)
    calibration_file = OUT/'P03_contact_fit/fit.json'
    proof = dict(probe=name, grip_time=grip, report_sha256=digest(source/'summary.json'),
                 model_sha256=digest(SOURCE/'model.xml'), source_sha256=digest(REFERENCE),
                 fit_sha256=digest(source/'fit.json') if fit else None, script_sha256=digest(__file__),
                 calibration_sha256=digest(calibration_file), physics_sha256=digest(Path(__file__).with_name('s11_cap.py')),
                 original_seeds=sorted({row['seed'] for row in historical}), train=list(TRAIN),
                 validation=list(VALIDATE), scales=list(SCALES), pulses=list(PULSES), pulse_start=PULSE_TICK)
    lock = output/'protocol.json'
    if lock.is_file():
        current = read(lock)
        if current != proof:
            if current != dict(proof, script_sha256=PRE_OFFSET_RUNNER):
                raise ValueError(f'S11 protocol changed at {lock}')
            # P01 and P02 have no archived contact fit. The legacy offset lookup
            # could not affect their rollouts. P03 stopped before its first label.
            if fit is not None and any(path != lock for path in output.iterdir()):
                raise ValueError(f'S11 fit-bearing run has data from the old runner at {output}')
        if not smoke and (output/'complete.json').is_file():
            return completed_pairs(output, current, historical, source)
    save(lock, proof)
    calibration = np.asarray(read(calibration_file)['ctrl'])
    start = np.asarray(simulator(True, grip, config, fit).meta['initial_ctrl'])
    source_start = np.asarray(CapPilot().meta['initial_ctrl'])
    adjustment = np.clip((calibration-source_start) * (.5 if fit else 1.), -.12, .12)
    checkpoint = output/'fit.json'
    if not smoke and not checkpoint.is_file():
        labels = collect(output, config, fit, grip, adjustment)
        methods = learn(output, labels)
        save(checkpoint, dict(protocol=proof, methods=methods, labels=len(labels),
                              train_controls=sum(row['controls'] for row in labels if row['seed'] in TRAIN),
                              validation_controls=sum(row['controls'] for row in labels if row['seed'] in VALIDATE)))
    scale = .5 if smoke else read(checkpoint)['methods']['recovery']['scale']
    cases = []
    for expected in historical[-1:] if smoke else historical:
        moving, seed = expected['moving'], expected['seed']
        initial, base, original = evaluate(moving, grip, config, fit, adjustment, seed, 0.)
        verify_original(source, expected, base, original)
        candidate_initial, candidate, mapped = evaluate(moving, grip, config, fit, adjustment, seed, scale)
        np.testing.assert_array_equal(initial, candidate_initial)
        stem = f"{'moving' if moving else 'fixed'}_{seed}"
        paths = (output/f'{stem}_original.npz', output/f'{stem}_recovery.npz')
        for path, trace in zip(paths, (original, mapped), strict=True):
            np.savez_compressed(path, initial_qpos=initial, **trace)
        cases.append(dict(original=base, recovery=candidate, selected_scale=scale, initial_target=start.tolist(),
                          original_trace_sha256=digest(paths[0]), recovery_trace_sha256=digest(paths[1])))
        print(name, grip, moving, seed, base['max_degrees'], candidate['max_degrees'], flush=True)
    save(output/'smoke.json' if smoke else output/'complete.json', dict(protocol=proof, pairs=cases))
    return cases


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--probe', type=int, choices=range(1, len(PROBES)+1))
    args = parser.parse_args()
    if args.probe is not None:
        probes = (PROBES[args.probe-1],)
    else:
        probes = PROBES[:1] if args.smoke else PROBES
    report = {}
    for name, grip in probes:
        group = f'{name}_grip{grip:g}'
        pairs = run(args.output/group, name, grip, args.smoke)
        report[group] = dict(cases=len(pairs), selected_scale=pairs[0]['selected_scale'])
        for arm in ('original', 'recovery'):
            rows = [pair[arm] for pair in pairs]
            report[group][arm] = dict(released=sum(row['released'] for row in rows),
                                      success=sum(row['success'] for row in rows),
                                      moving_max_degrees=[row['max_degrees'] for row in rows if row['moving']],
                                      moving_max_lift_m=[row['max_lift_m'] for row in rows if row['moving']])
        if not args.smoke and args.probe is None:
            save(args.output/'verified_progress.json',
                 dict(expected_pairs=22, verified_pairs=sum(row['cases'] for row in report.values()), probes=report))
    print('S11 same-initial-state reference pairs', sum(row['cases'] for row in report.values()), flush=True)


if __name__ == '__main__':
    main()
