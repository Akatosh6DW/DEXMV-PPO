"""Check the two published S19 cap panels using their retained weights, resets and traces."""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from oakink_cap_protocol import scenarios
from report_s19_fixed_cap_progress import STEPS, SUITE, checked_trace, digest, read


def check_snapshot():
    prior = read(SUITE / 'verified_progress.json')
    run = SUITE / 'training/recovery_R1_s401'
    config_file = run / 'run_config.json'
    config = read(config_file)
    fit_file = SUITE / 'map_R1/fit.json'
    mapped = fit_file.with_name('recovery_reference.npz')
    binding = config['s19']['mapping']
    fit = read(fit_file)
    if (config['seed'] != 401 or config['steps'] != STEPS[-1]
            or binding != prior['mapping'] or binding['fit_sha256'] != digest(fit_file)
            or binding['reference_sha256'] != digest(mapped)
            or fit['methods']['recovery']['reference_sha256'] != digest(mapped)
            or config['binary_model_sha256'] != digest(run/'model.mjb')):
        raise ValueError('Archived training parameters or mapping changed')
    weights = {}
    for step in STEPS:
        folder = run / f'step_{step:09d}'
        weight = digest(folder/'params.pkl')
        cases = read(folder/'episodes.json')
        if (any(len(values) != config['eval_count'] for values in cases.values())
                or dict(success=sum(cases['success']), release=sum(cases['released']), weight_sha256=weight)
                != prior['training']['recovery_R1/401'][str(step)]):
            raise ValueError(f'Archived training point differs at {step}')
        weights[str(step)] = weight
    complete = read(run/'complete.json')
    if not complete['complete'] or complete['final_params_sha256'] != weights[str(STEPS[-1])]:
        raise ValueError('Final checkpoint differs from training receipt')

    seeds = list(range(28500, 28564))
    first_resets = None
    results = {}
    for step in (0, 81920):
        folder = SUITE / 'heldout/recovery_R1_s401/nominal' / f'step_{step:09d}'
        report = read(folder/'report.json')
        published = prior['heldout'][f'recovery_R1/401/nominal/{step}']
        expected = dict(source_training_sha256=digest(config_file), scenario='nominal', seeds=seeds,
                        step=step, checkpoint_sha256=weights[str(step)], baseline=None, mapping_sha256=digest(mapped))
        if (report['s19'] != expected or report['checkpoint_sha256'] != expected['checkpoint_sha256']
                or report['seeds'] != seeds or report['development'] or report['overrides'] != scenarios()['nominal']
                or report['model_source_sha256'] != config['model_sha256']
                or report['reference_sha256'] != config['reference_sha256']
                or digest(folder/'report.json') != published['report_sha256']):
            raise ValueError(f'Archived panel identity differs at {step}')
        preview, initial = checked_trace(folder, report, 2)
        with np.load(folder/'initial_states.npz', allow_pickle=False) as data:
            np.testing.assert_array_equal(data['seeds'], seeds)
            qpos = data['qpos'].copy()
        np.testing.assert_array_equal(initial, qpos[:2])
        if first_resets is not None:
            np.testing.assert_array_equal(first_resets, qpos)
        first_resets = qpos
        cases = report['independent_audit']['episodes']
        if any(len(v) != len(seeds) for v in cases.values()):
            raise ValueError(f'Incomplete episode records at {step}')
        checked = dict(metrics=report['metrics'], tested_cases=len(seeds), complete_success=sum(cases['success']),
                       release=sum(cases['released']), entered_valid_hold=sum(v > 0 for v in cases['best_hold']),
                       preview_stage_counts=preview, report_sha256=digest(folder/'report.json'))
        if checked != published:
            raise ValueError(f'The published summary differs from the retained records at {step}')
        results[str(step)] = dict(tested_cases=len(seeds), complete_success=checked['complete_success'],
                                  released=checked['release'], full_traces_rechecked=2,
                                  report_sha256=checked['report_sha256'], trace_sha256=report['trace_sha256'],
                                  resets_sha256=digest(folder/'initial_states.npz'))
    return dict(training_seed=401, method='recovery_R1', condition='nominal', weights_sha256=weights,
                source_training_sha256=digest(config_file), mapping_reference_sha256=digest(mapped),
                published_progress_sha256=digest(SUITE/'verified_progress.json'), panels=results,
                scope='Snapshot audit of recorded labels and retained full traces. No additional held-out cases.',
                required_for_original_full_audit=config['s19']['original_protocol_sha256'])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = check_snapshot()
    content = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.write_text(content)
    else:
        print(content, end='')
