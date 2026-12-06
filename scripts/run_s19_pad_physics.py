"""Replay the archived pad-task solver controls with a frozen S19 reference."""

from argparse import ArgumentParser
from pathlib import Path
from subprocess import CalledProcessError

import numpy as np

from run_s19_early_cube import wait_for_memory
from run_s19_guidance_history import digest, read, save


ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT/'artifacts/orca_benchmark_suite'
S05 = {
    'P18_solver_ablation': ('noslip_0', 'noslip_1', 'noslip_5', 'noslip_10'),
    'P19_impratio_ablation': ('impratio_1', 'impratio_2', 'impratio_5', 'impratio_10'),
    'P20_impratio_narrow': ('impratio_2.2', 'impratio_2.5', 'impratio_3'),
}
S06 = {
    'P03_refine': 'P03_refine',
    'P05_probe': 'P05_impratio22',
    'P06_probe_retry': 'P06_impratio4',
    'P08_probe': 'P08_dt25_solref',
    'P09_probe': 'P09_implicit',
    'V01_no_hand_contact': 'P09_implicit',
}
S06_REFERENCE = {
    'P01_probe': ('P01_three_finger', 40),
    'P02_probe': ('P02_aligned_wrist', 40),
    'P04_probe': ('P04_linear', 12),
}
S05_REFERENCE = {
    'legacy': ('P01_pad_ik', 'P02_full_rotation', 'P03_source_x_up', 'P04_source_negative_y',
               'P13_free_wrist', 'P14_free_wrist_workspace', 'P16_nonpad_clearance'),
    'reconstructed': ('P05_mount_alignment', 'P06_close_before_release', 'P10_negative_y_mount'),
    'pad': ('P07_bounded_refinement', 'P08_refinement_bound24', 'P09_long_refinement',
            'P11_source_up_refinement', 'P12_refinement_bound40',
            'P15_original_mount_baseline', 'P17_original_mount_refinement'),
}
S05_METRICS = dict(legacy='best_hold_sec', reconstructed='reconstructed_pad_hold_sec', pad='pad_hold_sec')


def protocol(task):
    history = SUITE/task
    fits = SUITE/'S19'/task/'map_R1'
    fit = read(fits/'fit.json')
    mapped = fits/'recovery_reference.npz'
    if fit['task'] != task or fit['methods']['recovery']['ref_sha256'] != digest(mapped):
        raise ValueError(f'Frozen solver replay uses an unexpected mapping at {fits}')
    if task == 'S05':
        plans = {f'{group}/{name}': f'{group}/{name}' for group, names in S05.items() for name in names}
    else:
        plans = S06
    cases = {}
    for name, candidate in plans.items():
        folder = history/candidate
        source = folder/'reference.npz'
        model = folder/'model.xml'
        report = history/name/'report.json'
        rows = read(report)
        controls = ()
        if task == 'S05':
            controls = tuple(key for key in ('open_hand_control', 'no_hand_contact_control') if key in rows)
            rows = rows['episodes']
        elif name == 'P03_refine':
            rows = rows['validation']
        seeds = [row['seed'] for row in rows]
        expected_count = 2 if name == 'V01_no_hand_contact' else 4
        if (len(seeds) != expected_count or len(set(seeds)) != expected_count
                or digest(source) != fit['source_sha256']):
            raise ValueError(f'Archived case count or reference changed at {report}')
        cases[name] = dict(model=str(model), model_sha256=digest(model), source=str(source),
                           archive_report_sha256=digest(report), seeds=seeds, seconds=40,
                           controls=list(controls), disabled_hand_contacts=name == 'V01_no_hand_contact',
                           archival_episodes=rows)
    return dict(task=task, fit_sha256=digest(fits/'fit.json'), mapped=str(mapped),
                mapped_sha256=digest(mapped), cases=cases)


def cube_reference_protocol():
    history = SUITE/'S05'
    cases = {}
    for scorer, names in S05_REFERENCE.items():
        for name in names:
            folder = history/name
            path = folder/'report.json'
            archive = read(path)
            rows = archive['probes']
            source = folder/'reference.npz'
            if scorer == 'legacy':
                model = Path(archive['model'])
                seconds = archive['arguments']['seconds']
                if digest(model) != archive['model_sha256']:
                    raise ValueError(f'Archived cube model changed at {path}')
            else:
                model = folder/'model.xml'
                seconds = 40 if scorer == 'pad' else archive['seconds']
            seeds = list(range(5020, 5028) if scorer == 'pad' else range(5001, 5005))
            if [row['seed'] for row in rows] != seeds or any(row['duration_sec'] > seconds for row in rows):
                raise ValueError(f'Archived cube probe has different initial states or time at {path}')
            cases[name] = dict(model=str(model), model_sha256=digest(model), source=str(source),
                               source_sha256=digest(source), archive_report_sha256=digest(path), seeds=seeds,
                               seconds=seconds, controls=[], disabled_hand_contacts=False,
                               scorer=scorer, archival_episodes=rows)
    return dict(task='S05', mapping_scope='fit_each_historical_reference', cases=dict(sorted(cases.items())))


def cylinder_reference_protocol():
    history = SUITE/'S06'
    cases = {}
    for name, (source_dir, seconds) in S06_REFERENCE.items():
        report = history/name/'report.json'
        rows = read(report)
        seeds = [row['seed'] for row in rows]
        source = history/source_dir/'reference.npz'
        model = history/source_dir/'model.xml'
        if seeds != list(range(6101, 6105)) or any(row['duration_sec'] > seconds for row in rows):
            raise ValueError(f'Archived probe does not match the original reset population at {report}')
        cases[name] = dict(model=str(model), model_sha256=digest(model), source=str(source),
                           source_sha256=digest(source), archive_report_sha256=digest(report), seeds=seeds,
                           seconds=seconds, controls=[], disabled_hand_contacts=False, archival_episodes=rows)
    return dict(task='S06', mapping_scope='fit_each_historical_reference', cases=cases)


def published_reference_protocol(task):
    from restore_s19_pad_sources import published

    plan = published(task, 'early_reference_replay')
    output = SUITE/'S19'/task/'early_reference_replay'
    provenance = read(output/'coverage.json')['original_calibrations']
    for name, item in plan['cases'].items():
        for field in ('model', 'source'):
            if digest(Path(item[field])) != item[field+'_sha256']:
                raise ValueError(f'Published {field} differs for {task}/{name}')
        path = output/name/'original_calibration.json'
        calibration = read(path)
        if (digest(path) != provenance[name]['calibration_sha256'] or not calibration['exact_archive_match']
                or calibration['binding']['protocol_sha256'] != digest(output/'protocol.json')
                or calibration['binding']['case'] != name or calibration['episodes'] != item['archival_episodes']):
            raise ValueError(f'Published original calibration differs at {path}')
    return plan


def packet(path):
    with np.load(path, allow_pickle=False) as frozen:
        return dict(frozen)


def hand_controls(model_path, control, data, seed):
    import mujoco
    from refine_s05_reference import evaluate

    model = mujoco.MjModel.from_xml_path(model_path)
    if control == 'open_hand_control':
        opening = np.tile(data['ctrl'][-1], (800, 1))
        length = min(len(data['ctrl']), len(opening))
        opening[:length] = data['ctrl'][:length]
        opening[100:] = data['initial_ctrl']
        return evaluate(model, data, opening, seed, 40.)[0]
    cube = model.geom('cube').id
    model.geom_contype[cube], model.geom_conaffinity[cube] = 0, 4
    return evaluate(model, data, data['ctrl'], seed, 8.)[0]


def legacy_cube_probe(model, data, seed, item):
    import mujoco
    from probe_hic53_orca import native_rollout
    from s05_pad_contacts import pad_contacts

    trace, result = native_rollout(model, data['object_position'], data['object_quaternion'], data['ctrl'],
                                   seed, seconds=item['seconds'], initial_ctrl=data['initial_ctrl'])
    if item['scorer'] == 'legacy':
        return result
    state = mujoco.MjData(model)
    valid = []
    for index in range(len(trace['hold'])):
        state.qpos[:] = trace['qpos'][index]
        state.qvel[:] = trace['qvel'][index]
        state.ctrl[:] = trace['ctrl'][index]
        state.mocap_pos[:] = trace['mocap'][index]
        mujoco.mj_forward(model, state)
        good, bad, _ = pad_contacts(model, state)
        valid.append(bool((good > .02).all() and not (bad > .02).any() and trace['hold'][index] > 0))
    longest = count = 0
    for held in valid:
        count = count+1 if held else 0
        longest = max(longest, count)
    return dict(result, reconstructed_pad_hold_sec=longest*.05,
                reconstructed_pad_valid_fraction=float(np.mean(valid[59:])) if len(valid) > 59 else 0.)


def evaluate_arm(task, item, data):
    import mujoco

    if task == 'S05':
        from refine_s05_reference import evaluate
    else:
        from probe_s06_reference import rollout

    rows = []
    for seed in item['seeds']:
        model = mujoco.MjModel.from_xml_path(item['model'])
        if item['disabled_hand_contacts']:
            mask = model.geom_contype == 1
            model.geom_contype[mask] = model.geom_conaffinity[mask] = 0
        if task == 'S05':
            if item.get('scorer', 'pad') == 'pad':
                entry = evaluate(model, data, data['ctrl'], seed, item['seconds'])[0]
            else:
                entry = legacy_cube_probe(model, data, seed, item)
        else:
            entry = rollout(model, data, seed, seconds=item['seconds'])[0]
        rows.append(entry)
    controls = {control: hand_controls(item['model'], control, data, item['seeds'][0])
                for control in item['controls']}
    return dict(episodes=rows, controls=controls)


def replay(task, item, mapped):
    import mujoco

    source, remapped = packet(item['source']), packet(mapped)
    for name in ('initial_ctrl', 'object_position', 'object_quaternion'):
        np.testing.assert_array_equal(source[name], remapped[name])
    observations = {arm: evaluate_arm(task, item, data)
                    for arm, data in (('original', source), ('recovery', remapped))}
    measure = S05_METRICS[item.get('scorer', 'pad')] if task == 'S05' else 'hold_sec'
    original, recovery = ([row[measure] for row in observations[arm]['episodes']]
                          for arm in ('original', 'recovery'))
    archived = [row[measure] for row in item['archival_episodes']]
    return dict(mujoco_version=mujoco.__version__, observations=observations,
                mean_hold_original=float(np.mean(original)), mean_hold_recovery=float(np.mean(recovery)),
                archived_hold_replay_max_delta_sec=float(np.max(np.abs(np.subtract(original, archived)))))


def summarize_cases(output, plan):
    complete, calibrated, archived = {}, {}, plan['cases']
    protocol_hash = digest(output/'protocol.json')
    for name, item in archived.items():
        folder = output/name
        calibration = folder/'original_calibration.json'
        if calibration.is_file():
            baseline = read(calibration)
            episodes = baseline['episodes']
            if (baseline['binding']['protocol_sha256'] != protocol_hash
                    or baseline['binding']['case'] != name
                    or [row['seed'] for row in episodes] != item['seeds']
                    or baseline['exact_archive_match'] != (episodes == item['archival_episodes'])):
                raise ValueError(f'Calibration evidence changed at {calibration}')
            calibrated[name] = dict(cases=len(episodes), exact_archive_match=baseline['exact_archive_match'],
                                    calibration_sha256=digest(calibration))
        path = folder/'comparison.json'
        if not path.is_file():
            continue
        report = read(path)
        if report['binding'] != dict(protocol_sha256=protocol_hash, case=name):
            raise ValueError(f'Unexpected frozen inputs at {path}')
        arms = report['observations']
        if any([row['seed'] for row in arm['episodes']] != item['seeds']
               or set(arm['controls']) != set(item['controls']) for arm in arms.values()):
            raise ValueError(f'Incomplete native cases at {path}')
        complete[name] = dict(paired_seeds=len(item['seeds']), paired_controls=len(item['controls']),
                              comparison_sha256=digest(path),
                              hold_metric=S05_METRICS[item.get('scorer', 'pad')] if plan['task'] == 'S05'
                              else 'hold_sec',
                              mean_hold_seconds=[report['mean_hold_original'], report['mean_hold_recovery']],
                              archived_hold_replay_max_delta_sec=report['archived_hold_replay_max_delta_sec'])
        if plan['task'] == 'S06':
            complete[name]['strict_successes'] = [sum(row['success30'] for row in arms[key]['episodes'])
                                                  for key in ('original', 'recovery')]
    result = dict(complete=len(complete) == len(archived), verified_cases=len(complete),
                  expected_cases=len(archived), case_summaries=complete,
                  physical_rollouts=2*sum(row['paired_seeds']+row['paired_controls'] for row in complete.values()),
                  original_calibrations=calibrated,
                  calibration_rollouts=sum(item['cases'] for item in calibrated.values()))
    save(output/'coverage.json', result)
    return result


def verify_baselines(output, plan, selected, minimum):
    from mujoco import __version__

    for name in selected:
        item = plan['cases'][name]
        folder = output/name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/'original_calibration.json'
        binding = dict(protocol_sha256=digest(output/'protocol.json'), case=name,
                       mujoco_version=__version__)
        if path.is_file():
            result = read(path)
            if result['binding'] != binding:
                raise ValueError(f'Baseline has different frozen inputs at {path}')
        else:
            wait_for_memory(minimum, f'{plan["task"]} native calibration')
            simulated = evaluate_arm(plan['task'], item, packet(item['source']))
            observed = simulated['episodes']
            archived = item['archival_episodes']
            result = dict(binding=binding, episodes=observed, exact_archive_match=observed == archived)
            save(path, result, freeze=True)
        print(f'{plan["task"]} {name} original replay {len(result["episodes"])} cases, '
              f'exact_archive_match={result["exact_archive_match"]}', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('S05', 'S06'), required=True)
    parser.add_argument('--early-reference', action='store_true')
    parser.add_argument('--published-protocol', action='store_true',
                        help='Use the released early reference protocol, hashes and exact per-case calibration.')
    parser.add_argument('--baseline-only', action='store_true')
    parser.add_argument('--only', nargs='+')
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--minimum-memory-kib', type=int, default=7*1024**2)
    args = parser.parse_args()
    if args.baseline_only and not args.early_reference:
        parser.error('Baseline-only replay is for the early reference plan')
    if args.minimum_memory_kib < 1:
        parser.error('The available-memory threshold must be positive')
    if args.published_protocol:
        if not args.early_reference:
            parser.error('The published protocol applies only to early reference replays')
        plan = published_reference_protocol(args.task)
    elif args.early_reference:
        plan = cube_reference_protocol() if args.task == 'S05' else cylinder_reference_protocol()
    else:
        plan = protocol(args.task)
    cases = plan['cases']
    if args.only and not set(args.only) <= cases.keys():
        parser.error(f'Choose cases from {", ".join(cases)}')
    study = 'early_reference_replay' if args.early_reference else 'solver_reference_replay'
    output = SUITE/'S19'/args.task/study
    output.mkdir(parents=True, exist_ok=True)
    save(output/'protocol.json', plan, freeze=True)
    if args.audit:
        coverage = summarize_cases(output, plan)
        print(f'{args.task} solver and reference probes: {coverage["verified_cases"]}/{len(cases)} paired cases verified')
        return
    if args.baseline_only:
        verify_baselines(output, plan, args.only or cases, args.minimum_memory_kib)
        summarize_cases(output, plan)
        return
    failed = []
    for name in args.only or cases:
        folder = output/name
        folder.mkdir(parents=True, exist_ok=True)
        report = folder/'comparison.json'
        binding = dict(protocol_sha256=digest(output/'protocol.json'), case=name)
        if report.is_file():
            cached = read(report)
            if args.published_protocol and cached['observations']['original']['episodes'] != cases[name]['archival_episodes']:
                raise ValueError(f'Cached native calibration differs at {report}')
            if cached['binding'] != binding:
                raise ValueError(f'Replay has different frozen inputs at {report}')
            continue
        item = cases[name]
        mapping = {}
        try:
            wait_for_memory(args.minimum_memory_kib, f'{args.task} native reference replay')
            if args.early_reference:
                from run_s19_pad_history import mapped_reference

                mapped, fit_hash = mapped_reference(args.task, Path(item['model']), Path(item['source']),
                                                    args.minimum_memory_kib)
                mapping = dict(fit_sha256=fit_hash, mapped_sha256=digest(mapped))
            else:
                mapped = plan['mapped']
            result = replay(args.task, item, mapped)
            if args.published_protocol and result['observations']['original']['episodes'] != item['archival_episodes']:
                raise ValueError(f'Original native replay differs from published calibration for {name}')
            save(report, dict(binding=binding, **mapping, **result), freeze=True)
            print(f'{args.task} {name} hold {result["mean_hold_original"]:.3f} -> {result["mean_hold_recovery"]:.3f} s',
                  flush=True)
        except (OSError, CalledProcessError, RuntimeError, ValueError) as error:
            print(f'INCOMPLETE {args.task} {name}: {error}', flush=True)
            failed.append(name)
    summarize_cases(output, plan)
    if failed:
        raise RuntimeError(f'Incomplete native probes: {", ".join(failed)}')


if __name__ == '__main__':
    main()
