"""Verify early F01 archives and regenerate exactly the historical eight demo attempts."""

from argparse import ArgumentParser
import csv
from itertools import product
from pathlib import Path
import subprocess
import sys

import numpy as np

from run_s19_guidance_history import ROOT, SOURCE, digest, read, save


ARTIFACTS = ROOT/'artifacts/orca30'
F01 = ARTIFACTS/'confirmatory_f01'
ORIGINAL_DATA = ARTIFACTS/'video3d_demos_v1/trajectories.npz'
GEOMETRY = ARTIFACTS/'geometry_o04/report.json'


def archive_plan():
    manifest = read(F01/'manifest.json')
    seeds = manifest['training_seeds']
    dataset_hash = digest(ORIGINAL_DATA)
    if seeds != list(range(5)) or manifest['dataset_sha256'] != dataset_hash:
        raise ValueError('Original F01 seeds or BC data have changed')
    archive = read(ORIGINAL_DATA.with_name('report.json'))
    if (archive['source_provenance']['reference_sha256'] != digest(SOURCE)
            or archive['source_provenance']['geometry_sha256'] != digest(GEOMETRY)
            or archive['raw_control_steps'] != 6400 or archive['selected_control_steps'] != 4000):
        raise ValueError('The original dataset does not come from the frozen O22 replay')
    expected = list(range(0,1310721,81920))
    records = []
    for arm, seed in product(('scratch', 'bc'), seeds):
        directory = F01/f'{arm}_seed{seed}'
        cfg = read(directory/'run_config.json')
        with (directory/'metrics.csv').open() as file:
            curve = list(csv.DictReader(file))
        if (cfg['arm'] != arm or cfg['seed'] != seed or cfg['steps'] != expected[-1]
                or cfg['evals'] != len(expected) or cfg['bc_steps'] != 2000
                or cfg['demo_weight'] != (1000 if arm == 'bc' else 0)
                or (arm == 'bc' and cfg['dataset_sha256'] != dataset_hash)
                or cfg['model_sha256'] != digest(directory/'model.xml')
                or [int(row['step']) for row in curve] != expected):
            raise ValueError(f'Archived F01 recipe changed at {directory}')
        for step in expected:
            if not (directory/f'step_{step:09d}'/'params.pkl').is_file():
                raise ValueError(f'Missing observed F01 policy at {directory}, step {step}')
        records.append(dict(name=directory.name, archive=str(directory),
                            config_sha256=digest(directory/'run_config.json')))
    cases = read(F01/'heldout_summary.json')
    actual = {(r['arm'],r['seed'],r['kind']) for r in cases}
    if actual != set(product(('scratch','bc'),seeds,('selected','terminal'))) or len(cases) != len(actual):
        raise ValueError('Archived F01 held-out coverage changed')
    for row in cases:
        weights = Path(row['checkpoint'])/'params.pkl'
        if (not weights.is_file() or row['seeds'] != manifest['heldout_seeds']
                or not row['independent_counter_matches'] or not row['no_auto_reset']):
            raise ValueError(f'Incomplete independent evidence at {weights}')
    return dict(archive=str(F01), manifest_sha256=digest(F01/'manifest.json'), jobs=records,
                heldout_panels=len(cases), selected_demo_count=len(archive['selected_episode_indices']),
                nominal_demo_seeds=list(range(8)), geometry_sha256=digest(GEOMETRY))


def generate(root, fit, plan):
    mapped = fit/'recovery_reference.npz'
    provenance = read(fit/'fit.json')
    if (provenance['task'] != 'early_cube' or provenance['source_sha256'] != digest(SOURCE)
            or provenance['methods']['recovery']['ref_sha256'] != digest(mapped)):
        raise ValueError('F01 requires the already fitted O21 trajectory')
    prepared = root/'mapped'
    prepared.mkdir(exist_ok=True)
    reference = prepared/'reference.npz'
    if reference.exists() and digest(reference) != digest(mapped):
        raise ValueError('F01 reference differs from the frozen fit')
    reference.write_bytes(mapped.read_bytes())
    save(prepared/'report.json', dict(original_video_reference=str(SOURCE),
                                      reference_sha256=digest(mapped), fit_sha256=digest(fit/'fit.json')),
         freeze=True)
    subprocess.run([sys.executable, '-u', str(ROOT/'scripts/check_orca_benchmark.py'),
                    '--reference', str(reference), '--geometry', str(GEOMETRY),
                    '--seeds', '8', '--episode-steps', '800', '--output', str(root/'O22_R1')],
                   cwd=ROOT, check=True)
    source = root/'O22_R1/trajectories.npz'
    with np.load(source, allow_pickle=False) as data:
        holds = np.where(data['alive'],data['hold_sec'],0.).max(axis=1)
        alive = data['alive'].all(axis=1)
        eligible = alive & (holds >= 30.)
        if len(eligible) != len(plan['nominal_demo_seeds']):
            raise ValueError('Raw R1 demonstration count changed')
    indices = np.flatnonzero(eligible).tolist()
    if indices and not (root/'R1_demos/report.json').is_file():
        subprocess.run([sys.executable, '-u', str(ROOT/'scripts/select_orca_demos.py'),
                        str(source), '--output', str(root/'R1_demos')], cwd=ROOT, check=True)
    save(root/'demonstration_yield.json', dict(seeds=plan['nominal_demo_seeds'],
         original_accepted=plan['selected_demo_count'], recovery_accepted=len(indices),
         accepted_recovery_indices=indices, recovery_hold_sec=holds.tolist(),
         retained=alive.tolist(), raw_offline_steps=6400, online_ppo_steps=0))
    print('F01 demonstration yield', plan['selected_demo_count'], len(indices), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--fit', type=Path)
    args = parser.parse_args()
    plan = archive_plan()
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output/'archive_audit.json', plan)
    print('AUDITED F01', len(plan['jobs']), plan['heldout_panels'], flush=True)
    if args.fit is not None:
        generate(args.output, args.fit, plan)


if __name__ == '__main__':
    main()
