"""Compare both S13 controllers under the frozen isolated PPO timing recipe."""

from argparse import ArgumentParser
import csv
from fcntl import LOCK_EX, flock
import json
from pathlib import Path
from statistics import median
from time import time_ns

import jax

from resume_s19_s13_e1 import write_json
import run_s19_s13 as study
from s19_ppo_resume import instrument
import time_s13_ppo_update as recipe


METHODS = ('original', 'recovery_R1')


def verified(folder, expected_checkpoint):
    summary = json.loads((folder/'summary.json').read_text())
    with (folder/'throughput.csv').open() as stream:
        timing = list(csv.DictReader(stream))
    with (folder/'update_metrics.csv').open() as stream:
        updates = list(csv.DictReader(stream))
    needed = ['environment_first_compile', 'sampler_first_compile', 'online_collection_microbatch',
              'ppo_update_first_compile', *['ppo_update']*4, 'online_collection_microbatch', *['ppo_update']*4]
    if (summary['status'] != 'passed' or summary['task'] != 'S08'
            or not all(summary[name] for name in ('parameters_discarded', 'production_policy_unchanged'))
            or summary['checkpoint_sha256'] != expected_checkpoint
            or summary['source_sha256'] != study.digest(Path(recipe.__file__))
            or [row['stage'] for row in timing] != needed
            or (summary['control_steps'], summary['physics_substeps'], summary['ppo_updates']) != (160, 1600, 8)
            or any(sum(int(row[key]) for row in timing) != summary[key]
                   for key in ('control_steps', 'physics_substeps', 'ppo_updates'))
            or [(int(row['cycle']), int(row['epoch'])) for row in updates] != [(c, e) for c in range(2) for e in range(4)]):
        raise ValueError(f'Timing run did not match the isolated S13 recipe: {folder}')
    return summary, timing


def bindings():
    plan = json.loads((study.OUTPUT/'E2_controller_plan.json').read_text())
    mapped = study.selected_controller('S08', study.RUNS['S08'])
    if plan['bindings']['S08'] != mapped:
        raise ValueError('The selected S13 recovery controller changed')
    selection = json.loads((study.SUITE/'S08'/'selection.json').read_text())['selected']
    original = selection[f'residual_s{mapped["training_seed"]}']
    if study.digest(Path(original['checkpoint'])) != original['sha256']:
        raise ValueError('The archived S13 control checkpoint changed')
    return mapped, dict(original=original['sha256'], recovery_R1=mapped['checkpoint_sha256'])


def run_method(root, method, mapped, checkpoint):
    folder = root/method
    proof = folder/'verification.json'
    backend = jax.default_backend()
    identity = dict(method=method, backend=backend, devices=[str(device) for device in jax.devices()],
                    checkpoint_sha256=checkpoint, source_sha256=study.digest(Path(recipe.__file__)))
    if proof.is_file():
        if json.loads(proof.read_text()) != identity:
            raise ValueError(f'Timing provenance changed: {folder}')
        verified(folder, checkpoint)
        return
    if folder.exists():
        folder.rename(folder.with_name(f'{method}.partial.{time_ns()}'))
    runtime = study.mapped_runtime({'S08': mapped}) if method == 'recovery_R1' else study.Runtime
    benchmark, _ = instrument(recipe.main, (
        ('    folder=OUT/"E0_update_timing";folder.mkdir(parents=True,exist_ok=False)',
         '    folder=output;folder.mkdir(parents=True,exist_ok=False)'),
    ), Runtime=runtime, output=folder, write_json=write_json)
    benchmark()
    verified(folder, checkpoint)
    write_json(proof, identity)


def compare(root, checkpoints):
    runs = {}
    for method in METHODS:
        folder = root/method
        identity = json.loads((folder/'verification.json').read_text())
        summary, rows = verified(folder, checkpoints[method])
        runs[method] = dict(backend=identity['backend'], devices=identity['devices'],
                            checkpoint_sha256=summary['checkpoint_sha256'],
                            collection_seconds=sum(float(r['wall_time_s']) for r in rows if
                                                   r['stage']=='online_collection_microbatch'),
                            update_median_seconds=median(float(r['wall_time_s']) for r in rows if
                                                          r['stage']=='ppo_update'),
                            throughput_sha256=study.digest(folder/'throughput.csv'))
    left, right = (runs[method] for method in METHODS)
    if (left['backend'], left['devices']) != (right['backend'], right['devices']):
        raise ValueError('S13 timing comparisons require the same backend and device')
    write_json(root/'paired_timing.json', dict(scope='Isolated recipe per controller; no policy released',
                                               control_steps_per_arm=160, updates_per_arm=8, runs=runs))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--method', required=True, choices=(*METHODS, 'compare'))
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    options = parser.parse_args()
    mapped, checkpoints = bindings()
    root = study.OUTPUT/('E0_update_timing' if options.backend == 'cpu' else 'E0_update_timing_gpu')
    root.mkdir(parents=True, exist_ok=True)
    with (root/'timing.lock').open('a') as lock:
        flock(lock, LOCK_EX)
        if options.method == 'compare':
            compare(root, checkpoints)
        else:
            if jax.default_backend() != options.backend:
                raise ValueError(f'Timing was started on the wrong backend for {options.backend}')
            run_method(root, options.method, mapped, checkpoints[options.method])


if __name__ == '__main__':
    main()
