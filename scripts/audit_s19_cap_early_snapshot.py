"""Audit the retained fixed-bottle development runs with their original trace and dataset scorers."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from run_s19_cap_development import ARMS, JOBS, OUT, PURE, TEACHER, destination, points, verify_dataset
from run_s19_guidance_history import digest, read, save


def audit():
    archive = OUT/'archive.json'
    prior = OUT/'verified_progress.json'
    if (digest(archive) != '25c8cb98808c563291f41dfb9962aaa6c33b96772aca1a285849bfeaff949e37'
            or digest(prior) != 'a7d02eecdcac667b460085887ad0f497436ecced4064e67bd158a510ef7bebd0'):
        raise ValueError('Published CAP history inventory changed')
    original = read(archive)
    expected = read(prior)
    fit = OUT.parent/'map_R1/fit.json'
    mapped = fit.with_name('recovery_reference.npz')
    data = {arm: digest(verify_dataset(destination(arm,TEACHER))) for arm in ARMS}
    rows, episodes, checkpoints = {}, 0, 0
    for job, (method, budget, steps) in JOBS.items():
        pair = None
        arms = ARMS[:1] if job == PURE else ARMS
        for arm in arms:
            run = destination(arm,job)
            binding = read(run/'s19.json')
            config = read(run/'run_config.json')
            key = 'shared' if job == PURE else arm
            if (binding['arm'] != key or binding['backend'] != 'cpu' or
                    binding['archived_config_sha256'] != original[job]['config_sha256'] or
                    (config['method'],config['steps']) != (method,budget) or
                    config['evaluation_seeds'] != original[job]['seeds'] or
                    config['binary_model_sha256'] != digest(run/'model.mjb')):
                raise ValueError(f'Historical run binding differs at {job}/{arm}')
            if method == 'bc' and (binding['dataset_sha256'] != data[arm] or config['dataset_sha256'] != data[arm]):
                raise ValueError('BC teacher archive differs')
            if method == 'guided':
                parent = Path(config['bc_checkpoint'])
                if (parent.parent.parent != run.parent or binding['parent_sha256'] != digest(parent)
                        or digest(run/'initial_params.pkl') != binding['parent_sha256']
                        or config['bc_checkpoint_sha256'] != binding['parent_sha256']):
                    raise ValueError('Guided initialization differs')
            if binding['mapping']:
                if (arm != 'recovery' or binding['mapping']['fit_sha256'] != digest(fit)
                        or binding['mapping']['reference_sha256'] != digest(mapped)):
                    raise ValueError('Recovery mapping differs')
            resets, curve = points(run,config,steps)
            if pair is not None:
                np.testing.assert_array_equal(pair,resets)
            pair = resets
            if curve != expected['runs'][job][arm]['checkpoints']:
                raise ValueError(f'Physical trace differs from the published curve at {job}/{arm}')
            if job == PURE and expected['runs'][job][arm] != expected['runs'][job]['recovery']:
                raise ValueError('Shared pure-PPO control differs')
            rows[f'{job}/{key}'] = dict(steps=list(steps), cases_per_checkpoint=len(resets),
                                         successes=[p['row']['success'] for p in curve],
                                         release_rates=[p['row']['release_rate'] for p in curve],
                                         trace_sha256=[p['trace_sha256'] for p in curve],
                                         compiled_model_sha256=config['binary_model_sha256'])
            checkpoints += len(steps)
            episodes += len(steps)*len(resets)
    if len(rows) != expected['verified_runs'] or len(rows) != expected['expected_runs']:
        raise ValueError('Incomplete development matrix')
    return dict(verified_runs=len(rows), verified_checkpoints=checkpoints, development_rollouts=episodes,
                source_datasets=data, published_progress_sha256=digest(prior), runs=rows)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    result = audit()
    save(args.output,result,freeze=True)
    print({key: result[key] for key in ('verified_runs','verified_checkpoints','development_rollouts')})
