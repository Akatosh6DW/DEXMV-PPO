"""Account for one shared R1 map across the audited S02 and S04 runs."""

from argparse import ArgumentParser
from fcntl import LOCK_EX, flock
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from random import Random


def restricted_rows(rows, horizon):
    return {
        seed: {
            'r1': min(mapped, horizon) if mapped is not None else horizon,
            'original': min(original, horizon) if original is not None else horizon,
            'r1_confirmed': mapped is not None and mapped <= horizon,
            'original_confirmed': original is not None and original <= horizon,
        }
        for seed, (mapped, original) in rows.items()
    }


def build(s02_path, s04_path):
    sources = {path: path.read_bytes() for path in (s02_path, s04_path)}
    s02, s04 = (json.loads(sources[path]) for path in (s02_path, s04_path))
    cost = s02['label_cost']
    if cost != s04['recovery_mapping_cost'] or not cost['shared_across_training_seeds']:
        raise ValueError('S02 and S04 do not have the same archived mapping cost')
    reference = s02['registered_training_inputs']['r1_reference_sha256']
    if reference != s04['mapping_selection_equivalence']['policies']['recovery']['reference_sha256']:
        raise ValueError('S02 and S04 use different R1 references')

    s02_scope = s02['independent_convergence_summary']['original']
    s04_scope = s04['paired_recovery']['original']
    horizon = s02_scope['horizon_steps']
    threshold = s02_scope['threshold']
    if (threshold != s04['threshold'] or horizon != s04_scope['restricted_confirmation']['horizon']
            or not s04['complete']):
        raise ValueError('Incompatible early-budget comparison')
    s02_steps = s02['independent_threshold_pairs']['original']
    s04_steps = s04_scope['confirmed_steps']
    if (set(s02_steps) != set(map(str, s02_scope['training_seeds']))
            or set(s04_steps) != set(map(str, s04['training_seeds']))
            or set(s02_steps) & set(s04_steps)):
        raise ValueError('Unmatched or overlapping training runs')
    studies = {
        'S02': restricted_rows({seed: (row['mapped_confirmation_step'], row['comparator_confirmation_step'])
                                for seed, row in s02_steps.items()}, horizon),
        'S04': restricted_rows({seed: (row['recovery'], row['comparator'])
                                for seed, row in s04_steps.items()}, horizon),
    }
    totals = {name: {arm: sum(row[arm] for row in rows.values()) for arm in ('r1', 'original')}
              for name, rows in studies.items()}
    s02_means = s02_scope['capped_mean_confirmation_steps']
    s04_totals = s04_scope['cost_with_data_collection_and_budget_cap']['online_control_steps']
    if (not all(isclose(totals['S02'][arm], s02_means[summary] * len(s02_steps),
                        abs_tol=1e-7, rel_tol=0.)
                for arm, summary in (('r1', 'recovery_R1'), ('original', 'comparator')))
            or totals['S04'] != {'r1': s04_totals['recovery'], 'original': s04_totals['comparator']}):
        raise ValueError('Confirmation costs disagree with the independent reports')

    savings = [tuple(row['original']-row['r1'] for row in study.values()) for study in studies.values()]
    offline = sum(cost['control_steps'].values())
    rng = Random(1130)
    draws = sorted(sum(sum(rng.choices(study, k=len(study))) for study in savings) - offline
                   for _ in range(20_000))
    online_saved = sum(map(sum, savings))
    return dict(
        scope='S02 and S04 independent nominal checkpoints, restricted steps through a two-point confirmation',
        threshold=threshold, horizon=horizon, by_study=studies, shared_mapping=cost, reference_sha256=reference,
        online_totals_by_study=totals,
        source_sha256={path.name: sha256(content).hexdigest() for path, content in sources.items()},
        online_control_steps_saved=online_saved,
        net_control_steps_saved_with_training_labels=online_saved-cost['control_steps']['training'],
        net_control_steps_saved_with_training_and_validation=online_saved-offline,
        net_saved_paired_seed_bootstrap_95=[draws[499], draws[19499]],
    )


def publish(directory):
    output = directory/'S02_S04_shared_mapping_cost.json'
    with output.with_name(f'.{output.name}.lock').open('a') as lock:
        flock(lock, LOCK_EX)
        result = build(directory/'S02_repeats/cube_matrix.json', directory/'s04_all_training_seeds.json')
        temporary = output.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2)+'\n')
        temporary.replace(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('cube_directory', type=Path)
    args = parser.parse_args()
    publish(args.cube_directory)


if __name__ == '__main__':
    main()
