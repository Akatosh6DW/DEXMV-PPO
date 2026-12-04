"""Run S12's frozen reference-only holdouts ahead of the online training queue."""

from argparse import ArgumentParser
import os
from statistics import mean

import numpy as np

from report_s19_cube import paired
from run_s19_s12 import (ARCHIVE, OUTPUT, PANEL_BATCH, ROOT, check_panel, digest, failed_quality, frozen, mapping, panel,
                         read, reference_runs, wait_memory, write)


def report_condition(study, condition, anchors, sources, costs):
    seeds = study['conditions'][condition]['seeds']
    archived = ARCHIVE/'evaluation'/condition/'reference'
    archived_config_path = archived/'evaluation_config.json'
    original_config = read(archived_config_path)
    model_sha256 = original_config['model_sha256']
    run_fields = {'eval_start', 'eval_count', 'physics_workers', 'reference_sha256',
                  'source_config_sha256', 'source_run'}
    physical_config = {key: value for key, value in original_config.items() if key not in run_fields}
    if digest(archived/'model.xml') != model_sha256:
        raise ValueError(f'S12 archived reference model changed at {archived}')
    root = OUTPUT/'heldout'/condition
    outcomes = {name: [] for name, _, _ in sources}
    evidence = {name: [] for name, _, _ in sources}
    for offset in range(0, len(seeds), PANEL_BATCH):
        batch = seeds[offset:offset+PANEL_BATCH]
        folders = {name: root/name/'step_000000000/batches'/f'seed_{batch[0]}' for name in outcomes}
        if not all((folder/'summary.json').is_file() for folder in folders.values()):
            break
        for name, _, run in sources:
            folder = folders[name]
            config = read(folder/'evaluation_config.json')
            if (digest(folder/'model.xml') != model_sha256
                    or {key: value for key, value in config.items() if key not in run_fields} != physical_config):
                raise ValueError(f'S12 replay used a different physical model or scoring configuration at {folder}')
            outcomes[name].extend(check_panel(folder, run, condition, batch, anchors[offset:offset+len(batch)], None))
            evidence[name].append(dict(path=str(folder.relative_to(OUTPUT)),
                                       episodes_sha256=digest(folder/'episodes.json')))
    if not all(outcomes.values()):
        raise ValueError(f'No complete paired batches for {condition}')
    arms = {name: dict(strict={row['seed']: int(row['success15']) for row in rows},
                       physical=sum(row['physical_success15'] for row in rows),
                       mean_hold_sec=mean(row['best_hold_sec'] for row in rows),
                       peak_strain=max(row['max_principal_strain'] for row in rows),
                       failed_episode_quality=failed_quality(rows, study['config']),
                       batch_sources=evidence[name]) for name, rows in outcomes.items()}
    recovery, original = (arms[arm]['strict'] for arm in ('reference_R1', 'reference_original'))
    comparison = paired(recovery, original)
    original_rows, recovery_rows = (outcomes[name] for name in ('reference_original', 'reference_R1'))
    gained, lost = [], []
    for original_row, recovery_row in zip(original_rows, recovery_rows, strict=True):
        if original_row['success15'] == recovery_row['success15']:
            continue
        collection = gained if recovery_row['success15'] else lost
        collection.append(dict(seed=original_row['seed'], original_forbidden_peak_n=original_row['forbidden_force_max_n'],
                               recovery_forbidden_peak_n=recovery_row['forbidden_force_max_n']))
    write(OUTPUT/f'{condition}_reference_progress.json',
          dict(condition=condition, seeds=list(recovery), registered_total=len(seeds), model_sha256=model_sha256,
               archived_config_sha256=digest(archived_config_path), arms=arms,
               paired=comparison, gained_case_contact=gained, lost_case_contact=lost, offline_mapping=costs))
    print(f'S12 {condition} verified pairs: {len(recovery)}/{len(seeds)}. '
          f'Original: {sum(original.values())}. R1: {sum(recovery.values())}.', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=2)
    parser.add_argument('--minimum-memory-kib', type=int, default=2_950_000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--first-nominal-batch-only', action='store_true',
                      help='Complete the first paired nominal batch using the full panel protocol')
    mode.add_argument('--report-nominal', dest='report_condition', action='store_const', const='nominal',
                      help='Audit committed nominal pairs without physics')
    mode.add_argument('--report-condition', help='Audit committed pairs for the specified frozen condition')
    mode.add_argument('--report-all', action='store_true', help='Audit committed pairs for every frozen condition')
    args = parser.parse_args()
    os.environ['JAX_PLATFORMS'] = 'cpu'
    path = str(ROOT/'Aero-Hand/sim_rl/mujoco_playground')
    os.environ['PYTHONPATH'] = path+os.pathsep+os.environ.get('PYTHONPATH', '')
    study, _, anchors = frozen()
    if args.report_condition is not None and args.report_condition not in study['conditions']:
        parser.error(f'Choose a frozen condition: {", ".join(study["conditions"])}')
    mapped, costs = mapping()
    if not (OUTPUT/'reference_binding_R1/summary.json').is_file():
        if args.report_condition is not None or args.report_all:
            parser.error('The R1 reference binding must exist to audit paired cases')
        wait_memory(args.minimum_memory_kib)
    sources = reference_runs(study, mapped)
    if args.report_condition is not None or args.report_all:
        conditions = study['conditions'] if args.report_all else (args.report_condition,)
        for condition in conditions:
            report_condition(study, condition, anchors[condition], sources, costs)
        return
    if args.first_nominal_batch_only:
        seeds = study['conditions']['nominal']['seeds']
        first = seeds[:PANEL_BATCH]
        scores = {}
        for name, reference, run in sources:
            folder = OUTPUT/'heldout/nominal'/name/'step_000000000/batches'/f'seed_{first[0]}'
            if not (folder/'summary.json').is_file():
                panel(run, name, 0, 'nominal', seeds, anchors['nominal'], args.workers, reference, batch_limit=1,
                      minimum_memory=args.minimum_memory_kib)
            rows = check_panel(folder, run, 'nominal', first, anchors['nominal'][:len(first)], None)
            scores[name] = dict(strict={row['seed']: int(row['success15']) for row in rows},
                                physical=sum(row['physical_success15'] for row in rows),
                                episodes_sha256=digest(folder/'episodes.json'))
        write(OUTPUT/'first_nominal_reference_batch.json', dict(seeds=first, arms=scores, offline_mapping=costs,
              paired=paired(scores['reference_R1']['strict'], scores['reference_original']['strict'])))
        return
    results = {}
    for condition, options in study['conditions'].items():
        seeds = options['seeds']
        scores = {}
        for name, reference, run in sources:
            scores[name] = panel(run, name, 0, condition, seeds, anchors[condition], args.workers, reference,
                                 minimum_memory=args.minimum_memory_kib)
        original, recovery = (scores[arm]['strict'].astype(int) for arm in ('reference_original', 'reference_R1'))
        results[condition] = dict(count=len(seeds), arms={name: dict(row, strict=int(np.sum(row['strict'])))
                                                         for name, row in scores.items()},
                                  paired=paired(dict(zip(seeds, recovery, strict=True)),
                                                dict(zip(seeds, original, strict=True))))
        write(OUTPUT/'reference_comparison.json', dict(expected_conditions=len(study['conditions']),
              verified_conditions=len(results), offline_mapping=costs, conditions=results))


if __name__ == '__main__':
    main()
