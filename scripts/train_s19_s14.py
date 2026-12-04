"""Repeat S14 contact-v2 PPO with the archived or the remapped reference."""

from argparse import ArgumentParser
import csv
from importlib import import_module
import json
from pathlib import Path
import sys
from unittest.mock import patch

import jax
import numpy as np

import run_s14_condition_mixture as mixture
import run_s14_job as job
import run_s14_latched_motion as latched
import run_s14_motion_domains as motion_domains
from s13_runtime import digest, write_csv, write_json
from s19_ppo_resume import EpochStore, implementation, instrument


ROOT = job.runner.ROOT
ARCHIVE = ROOT/'artifacts/orca_benchmark_suite/S14'
OUTPUT = ROOT/'artifacts/orca_benchmark_suite/S19/S14'
SOURCE = ARCHIVE/'contact_v2_inputs'
PARENT = SOURCE/'initialization/params.pkl'
ENTRY_POINTS = {
    'single': 'run_s14_critic', 'position': 'run_s14_position_reward', 'friction_mixture': 'run_s14_mixture',
    'warmup': 'run_s14_critic_warmup', 'margin': 'run_s14_pad_margin', 'mixture': mixture.__name__,
    'latched': latched.__name__, 'banks': motion_domains.__name__,
}


def stage_transfer(fit_path, destination):
    fit = json.loads(fit_path.read_text())
    cfg_source = PARENT.parent/'run_config.json'
    config = json.loads(cfg_source.read_text())
    reference = fit_path.with_name('recovery_reference.npz')
    if (fit['task'] != 'S07' or config['method'] != 'residual' or config['actor_dim'] != 123
            or digest(SOURCE/'model.xml') != fit['model_sha256'] or config['model_sha256'] != fit['model_sha256']
            or digest(SOURCE/'reference.npz') != fit['source_sha256'] or config['reference_sha256'] != fit['source_sha256']
            or digest(reference) != fit['methods']['recovery']['ref_sha256']):
        raise ValueError('The mapped reference or frozen parent differs from S14 contact-v2')
    with np.load(SOURCE/'reference.npz', allow_pickle=False) as original, np.load(reference, allow_pickle=False) as new:
        for field in ('initial_ctrl', 'object_position', 'object_quaternion'):
            np.testing.assert_array_equal(original[field], new[field])
        if new['ctrl'].shape != (801, original['ctrl'].shape[1]) or not np.isfinite(new['ctrl']).all():
            raise ValueError('The remapped controls must cover the original hand for the full 40 seconds')
        np.testing.assert_allclose(new['time'], np.arange(801)*.05, atol=2e-6, rtol=0.)
    manifest = destination/'transfer.json'
    packet = dict(fit=str(fit_path.resolve()), fit_sha256=digest(fit_path),
                  source_model_sha256=config['model_sha256'], source_reference_sha256=config['reference_sha256'],
                  remapped_reference_sha256=digest(reference), source_checkpoint=str(PARENT.resolve()),
                  source_checkpoint_sha256=digest(PARENT), source_config_sha256=digest(cfg_source),
                  training_steps=0, copied_optimizer=False, role='same frozen weights evaluated under the new reference')
    checkpoint = destination/'initialization/params.pkl'
    expected_config = dict(config, reference_sha256=digest(reference), reference=str(reference.resolve()),
                           role='untrained cross-reference initializer', transfer_manifest=str(manifest))
    for path, source in ((destination/'model.xml', SOURCE/'model.xml'),
                         (destination/'reference.npz', reference), (checkpoint, PARENT)):
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_symlink():
            path.symlink_to(source.resolve())
        if path.resolve() != source.resolve():
            raise ValueError(f'Unexpected staged input: {path}')
    for path, expected in ((manifest, packet), (checkpoint.parent/'run_config.json', expected_config)):
        if path.is_file() and json.loads(path.read_text()) != expected:
            raise ValueError(f'Staged provenance changed: {path}')
        write_json(path, expected)
    return checkpoint


def read_rows(path):
    if not path.is_file():
        return []
    with path.open() as stream:
        rows = []
        for row in csv.DictReader(stream):
            step = int(row.pop('step'))
            condition = row.pop('condition', None)
            values = {name: float(value) if value else None for name, value in row.items()}
            rows.append(dict(values, step=step, **({'condition': condition} if condition is not None else {})))
        return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=ENTRY_POINTS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fit', type=Path)
    parser.add_argument('--resume', action='store_true')
    args, rest = parser.parse_known_args()
    output = args.output.resolve()
    if not output.is_relative_to(OUTPUT) or set(rest).intersection(('--input', '--method', '--checkpoint')):
        parser.error('Use a run under S19/S14 with the frozen contact-v2 teacher')
    input_dir, checkpoint = SOURCE, PARENT
    if args.fit:
        input_dir = OUTPUT/'recovery_input'
        checkpoint = stage_transfer(args.fit, input_dir)
    command = ['--input', str(input_dir), '--output', str(output), '--method', 'residual',
               '--checkpoint', str(checkpoint), *rest]
    ppo, library = implementation()
    entry = import_module(ENTRY_POINTS[args.family])
    sources = (job, job.runner, latched, motion_domains, mixture, entry)
    recipe = dict(family=args.family, command=command, library_sha256=library,
                  source_sha256={Path(m.__file__).name: digest(m.__file__) for m in sources},
                  reference_sha256=digest(input_dir/'reference.npz'), model_sha256=digest(input_dir/'model.xml'),
                  initial_parent_sha256=digest(checkpoint), fit_sha256=digest(args.fit) if args.fit else None)
    saved = output/'s19_resume.json'
    store = EpochStore(output/'ppo_state.pkl', recipe)
    if args.resume and json.loads(saved.read_text()) != recipe:
        raise ValueError('Saved S14 optimizer state binds to a different recipe')
    previous = store.load() if args.resume and store.path.exists() else None
    previous_step = previous[1] if previous else 0

    def records(path):
        rows = read_rows(path) if args.resume else []
        if rows and max(row['step'] for row in rows) > previous_step:
            raise ValueError(f'Metrics are newer than the optimizer state: {path}')
        return rows

    def write_metrics(path, rows):
        pending = path.with_suffix('.tmp')
        write_csv(pending, rows)
        pending.replace(path)

    def train_on_cpu(**kwargs):
        ppo.__globals__['optax'] = job.runner.train.optax
        write_json(saved, recipe)
        return ppo(**kwargs, s19_restore=previous, s19_commit=store.save)

    driver, _ = instrument(job.runner.main, (
        ('args.output.mkdir(parents=True, exist_ok=False)', 'args.output.mkdir(parents=True, exist_ok=resume)'),
        ('assert jax.default_backend() == "gpu", "Use the authorized host GPU execution environment"',
         'assert jax.default_backend() == "cpu", "Use the S19 CPU interpreter"'),
        ('sources.mkdir()', 'sources.mkdir(exist_ok=resume)'),
        ('    rows = []\n', '    rows = records(args.output/"metrics.csv")\n'),
        ('    def callback(step, _policy, current):\n', '    def callback(step, _policy, current):\n'
         '        if rows and rows[-1]["step"] == int(step):\n            return\n'),
        ('directory.mkdir(exist_ok=False)', 'directory.mkdir(exist_ok=True)'),
        ('        with (args.output / "metrics.csv").open("w") as handle:\n',
         '        temporary = args.output / "metrics.tmp"\n        with temporary.open("w") as handle:\n'),
        ('        print(json.dumps(row), flush=True)\n',
         '        temporary.replace(args.output / "metrics.csv")\n        print(json.dumps(row), flush=True)\n'),
    ), records=records, resume=args.resume)
    job_main = job.main

    def run_job():
        active_job, _ = instrument(job_main, (
            ('runner.ROOT / "artifacts/orca_benchmark_suite/S14"', 'destination'),
            ('    rows = []\n', '    rows = records(output/"robustness_metrics.csv")\n'),
            ('            for name, evaluate in evaluations.items():\n',
             '            complete = {r["condition"] for r in rows if r["step"] == int(step)}\n'
             '            for name, evaluate in evaluations.items():\n'
             '                if name in complete:\n                    continue\n'),
        ), destination=OUTPUT, records=records, write_csv=write_metrics)
        active_job()

    def run_cpu_driver():
        driver.__globals__.update(OrcaS05Grasp=job.runner.OrcaS05Grasp, evaluator=job.runner.evaluator,
                                  summarize=job.runner.summarize)
        driver()

    latched_entry, _ = instrument(latched.main, (
        ('if output.exists():', 'if output.exists() and not resume:'),
        ('initial_dir.mkdir(parents=True, exist_ok=False)', 'initial_dir.mkdir(parents=True, exist_ok=resume)'),
    ), resume=args.resume)
    if jax.default_backend() != 'cpu':
        raise ValueError('Use the S19 CPU interpreter')
    run_entry = entry.main
    if args.family == 'latched':
        run_entry = latched_entry
    if args.family in ('position', 'margin'):
        run_entry, _ = instrument(entry.main, (('if output.exists():', 'if output.exists() and not resume:'),),
                                  resume=args.resume)
    with (patch.object(job, 'main', run_job), patch.object(job.runner, 'main', run_cpu_driver),
          patch.object(job.runner.train, 'train', train_on_cpu), patch.object(latched, 'main', latched_entry),
          patch.object(sys, 'argv', [sys.argv[0], *command])):
        run_entry()


if __name__ == '__main__':
    main()
