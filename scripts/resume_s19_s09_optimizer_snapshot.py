"""Resume the four published optimizer comparisons with intact native configurations and metrics."""
from argparse import ArgumentParser
import csv
import fcntl
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

import run_s19_s09_optimizer_history as study
from evaluate_s19_pose import archived_reset_file
from run_s19_early_cube import wait_for_memory

JOBS = ('E11_residual_scaled_noise_lr', 'E43_residual_temporal80',
        'E52_residual_temporal_s14102', 'E54_residual_temporal_s14103')
ARCHIVE_SHA = '58e3ef5ec0fc35bb691bca0e10425f6e5dd09ce5f565a6e0b231cbd3bc1dc4d7'
PILOT = study.OUTPUT
EXPECTED_UNIFORM_SHA = '68bb3599f07ea8f79c43abc642b954e0e3d66374d4ca58560bc0f8480307ea05'


def checked(path, expected):
    actual = study.digest(path)
    if actual != expected:
        raise ValueError(f'Published S09 input differs at {path}')
    return actual


def source_recipe(job):
    archive = PILOT/'archived_curves.json'
    checked(archive,ARCHIVE_SHA)
    row = study.read(archive)['jobs'][job]
    recipe = row['recipe']
    cfg_path = study.HISTORY/job/'run_config.json'
    metrics = cfg_path.with_name('metrics.csv')
    checked(cfg_path,recipe['historical_config_sha256'])
    checked(metrics,recipe['historical_metrics_sha256'])
    checked(Path(study.__file__),recipe['source_sha256'])
    cfg = study.read(cfg_path)
    if (row['parent'] or cfg['checkpoint'] or cfg['method'] != 'residual' or cfg['orientation'] != 'uniform'
            or (cfg['seed'],cfg['eval_count']) != (row['train_seed'],row['cases_per_point'])
            or cfg['eval_start'] != 130000 or cfg['steps'] != row['steps'][-1]):
        raise ValueError(f'Unsupported historical lineage at {job}')
    if recipe['reward'] or recipe['teacher'] or recipe['transition'] or recipe['rollout_variants']:
        raise ValueError('These four comparisons only vary the published optimizer settings')
    if recipe['temporal']:
        checked(study.ROOT/'scripts/run_s09_temporal_ppo.py',recipe['temporal']['source_sha256'])
    with metrics.open() as file:
        old = list(csv.DictReader(file))
    if [int(v['step']) for v in old] != row['steps']:
        raise ValueError('Historical development grid changed')
    for v in old:
        if abs(float(v['success30'])-row['successes'][v['step']]/cfg['eval_count']) > 1e-7:
            raise ValueError('Historical success counts differ')
    for file, key in (('model.xml','model_sha256'),('reference.npz','reference_sha256')):
        checked(Path(cfg['input'])/file, cfg[key])
    return cfg, row['steps'], recipe, None


def compare(job, output, minimum):
    cfg, steps, _, _ = source_recipe(job)
    policies, scores, curves = {}, {}, {}
    common = None
    for arm in study.ARMS:
        wait_for_memory(minimum,f'S09 {job}/{arm}')
        with patch.object(study,'source_recipe',source_recipe), patch.object(study,'OUTPUT',output):
            policies[arm] = study.train(job,arm)
        scores[arm], initial, curves[arm] = study.development(policies[arm],cfg,steps)
        if common is not None:
            np.testing.assert_array_equal(common,initial)
        common = initial
    folder = output/job
    old = study.read(PILOT/'archived_curves.json')['jobs'][job]
    study.save(folder/'paired_development_handoff.json',dict(steps=steps, cpu=curves, archived_gpu=old['curve'],
        historical_successes=old['successes'], archive_sha256=ARCHIVE_SHA, matched_cpu_development_resets=True,
        historical_development_qpos_available=False, paired_cpu={step:study.paired(scores['recovery'][step],
        scores['original'][step]) for step in steps}))
    wait_for_memory(minimum, f'S09 {job}/independent')
    target = folder/'heldout'
    subprocess.run([sys.executable,str(study.ROOT/'scripts/evaluate_s19_pose.py'),'--task','S09','--output',str(target),
                    '--verify-archived-resets','--strata','uniform','--steps',*map(str,steps),'--run',
                    str(policies['recovery']),str(policies['original'])],check=True)
    report = study.audit(target,'S09',['recovery','original'],['uniform'],steps)
    study.save(folder/'independent.json',report)


def run_jobs(output, minimum):
    failures = {}
    for job in JOBS:
        source_recipe(job)
        try:
            compare(job, output, minimum)
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            failures[job] = str(error)
            print(job, 'incomplete', error, flush=True)
    if failures:
        raise RuntimeError(f'Unfinished optimizer comparisons: {failures}')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs',action='store_true')
    parser.add_argument('--minimum-memory-kib',type=int,default=6_000_000)
    args = parser.parse_args()
    if args.minimum_memory_kib < 1:
        parser.error('Positive memory threshold required')
    checked(archived_reset_file('S09','uniform'),EXPECTED_UNIFORM_SHA)
    if args.check_inputs:
        for job in JOBS:
            source_recipe(job)
            print(job, 'original recipe, source and complete old metrics verified', flush=True)
    else:
        output = PILOT/'handoff_20261206'
        output.mkdir(parents=True, exist_ok=True)
        with (output/'.run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            run_jobs(output, args.minimum_memory_kib)
