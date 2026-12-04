"""Measure displacement in the archived S03 zero-residual calibration previews."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_orca_s03 import verify_trace
from replay_s19_s03_tests import complete
from report_s19_s02 import initial_states
from run_s19_guidance_history import digest, read, save
from run_s19_s03_development import OUTPUT, force_jobs


ARMS = ('original', 'recovery_R1')
PUSH_START = 200
RECOVERY_FRAME = 223
CUBE_XY = slice(17, 19)


def summarize(values):
    return dict(median=float(np.median(values)), minimum=float(np.min(values)), maximum=float(np.max(values)))


def measure(root, cases, jobs):
    calibration_path = root/'comparison.json'
    calibration = read(calibration_path)
    if not calibration['matched_qpos'] or calibration['cases'] != cases:
        raise ValueError('S03 calibration does not have the registered paired initial states')
    reset = {}
    anchors = {}
    records = {}
    for name, registered in jobs:
        force = registered['push_force']
        measurements = {}
        model = {}
        for arm in ARMS:
            job = root/arm/f'{name}.json'
            run = root/arm/name
            if not complete(run, job, cases[0], len(cases), False):
                raise ValueError(f'Missing registered force replay at {run}')
            config_path = run/'run_config.json'
            config = read(config_path)
            episodes_path = run/'evaluation/episodes.json'
            episodes = read(episodes_path)
            if config['method'] != 'zero' or config['push_force'] != force:
                raise ValueError(f'The applied S03 calibration force or controller changed at {run}')
            model[arm] = config['model_sha256']
            initial_path = run/'evaluation/initial_states.npz'
            qpos = initial_states(initial_path, cases)
            np.testing.assert_array_equal(qpos, reset.setdefault('cases', qpos))
            trace_path = run/'evaluation/preview_trajectories.npz'
            with np.load(trace_path, allow_pickle=False) as data:
                trace = {key: data[key] for key in data.files}
            verify_trace(trace, episodes[:len(trace['qpos'])], config, force)
            if np.any(trace['requested_residual']):
                raise ValueError(f'S03 zero residual calibration applied a correction at {run}')
            effective_residual = float(np.max(np.abs(trace['effective_residual'])))
            if effective_residual > 1e-6:
                raise ValueError(f'S03 applied control differs from the zero-residual reference at {run}')

            physical_prefix = trace['qpos'][:, :PUSH_START]
            np.testing.assert_array_equal(physical_prefix, anchors.setdefault(arm, physical_prefix))
            if not np.all(trace['active'][:, PUSH_START:RECOVERY_FRAME+1]):
                raise ValueError(f'Incomplete saved response window at {run}')
            for frame, flag in ((PUSH_START-1, 'valid_before_push'), (RECOVERY_FRAME, 'valid_one_second_after_push')):
                valid = trace['alive'][:, frame] & (trace['hold'][:, frame] > 0)
                np.testing.assert_array_equal(valid, [e[flag] for e in episodes[:len(valid)]])
            first = trace['qpos'][:, PUSH_START-1:PUSH_START, CUBE_XY]
            window = trace['qpos'][:, PUSH_START:RECOVERY_FRAME+1, CUBE_XY]
            excursion = np.linalg.norm((window-first)*1000, axis=-1).max(axis=1)
            row = dict(
                preview_peak_xy_excursion_mm=excursion.tolist(),
                preview_excursion_summary_mm=summarize(excursion),
                effective_residual_max_rad=effective_residual,
                pre_and_post_valid=sum(e['valid_before_push'] and e['valid_one_second_after_push'] for e in episodes),
                strict_success=sum(e['clean_success30'] for e in episodes),
                config_sha256=digest(config_path), initial_states_sha256=digest(initial_path),
                episodes_sha256=digest(episodes_path), previews_sha256=digest(trace_path))
            measurements[arm] = row
        if len(set(model.values())) != 1:
            raise ValueError(f'S03 calibration models differ at {force} N')

        original, recovery = (np.asarray(measurements[arm]['preview_peak_xy_excursion_mm']) for arm in ARMS)
        records[force] = dict(forces_by_arm=measurements, model_sha256=model['original'],
                              preview_cases=cases[:len(original)],
                              recovery_minus_original_excursion_mm=summarize(recovery-original))
    return dict(scope='S03 zero-residual force calibration, matched pre-push poses within each reference',
                independent_training_seeds=0, calibration_cases=cases, frames=[PUSH_START, RECOVERY_FRAME],
                calibration_sha256=digest(calibration_path), frozen_test_force_n=calibration['frozen_test_force_n'],
                forces=records)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    cases, jobs = force_jobs()
    result = measure(OUTPUT/'force_development', cases, jobs)
    save(args.output, result)
    for force, row in result['forces'].items():
        print(force, [row['forces_by_arm'][arm]['preview_excursion_summary_mm']['median'] for arm in ARMS])


if __name__ == '__main__':
    main()
