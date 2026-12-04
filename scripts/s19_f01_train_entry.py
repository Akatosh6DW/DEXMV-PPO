"""Persist the original F01 PPO optimizer and simulator state between evaluations."""

from argparse import ArgumentParser
import csv
from pathlib import Path
import sys
from unittest.mock import patch

import jax

from run_s19_guidance_history import digest, read, save
from s19_ppo_resume import EpochStore, implementation, instrument
import train_orca_comparison as historical


def main():
    parser = ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('--resume-s19', action='store_true')
    args, command = parser.parse_known_args()
    flags = dict(zip(command[:-1], command[1:]))
    if any(option not in flags for option in ('--output', '--dataset', '--steps', '--evals')):
        parser.error('The original F01 training flags are required')
    output = Path(flags['--output'])
    run, optimizer_hash = implementation()
    source = Path(historical.__file__)
    recipe = dict(command=command, optimizer_sha256=optimizer_hash, backend=jax.default_backend(),
                  trainer_sha256=digest(source), wrapper_sha256=digest(Path(__file__)),
                  environment_sha256=digest(source.with_name('orca_benchmark_env.py')),
                  dataset_sha256=digest(Path(flags['--dataset'])))
    manifest = output/'immutable_recipe.json'
    metrics = output/'metrics.csv'
    store = EpochStore(output/'ppo_state.pkl', recipe)
    previous, rows = None, []
    elapsed, recorded_bc_sec = 0., 0.
    if args.resume_s19:
        if read(manifest) != recipe:
            raise ValueError('F01 cannot resume with a different backend or PPO recipe')
        previous = store.load() if store.path.exists() else None
        if metrics.exists():
            with metrics.open() as file:
                rows = [dict({key: float(value) for key, value in row.items()}, step=int(row['step']))
                        for row in csv.DictReader(file)]
        last = previous[1] if previous is not None else 0
        interval = int(flags['--steps']) // (int(flags['--evals'])-1)
        expected = list(range(0,last+1,interval))
        if [r['step'] for r in rows] not in (expected, expected[:-1]):
            raise ValueError('Saved F01 curve does not match the durable PPO state')
        if rows:
            elapsed = rows[-1]['elapsed_sec']
        metadata = output/'run_config.json'
        if metadata.is_file():
            recorded_bc_sec = read(metadata)['bc_sec']

    def bind():
        save(manifest, recipe, freeze=True)

    def epoch_training(**kwargs):
        return run(**kwargs, s19_restore=previous, s19_commit=store.save)

    entry, _ = instrument(historical.main, (
        ('args.output.mkdir(parents=True, exist_ok=False)',
         'args.output.mkdir(parents=True, exist_ok=resume)\n    bind()'),
        ('    bc_time = 0\n    if args.arm == "bc":',
         '    bc_time = recorded_bc_sec\n    if args.arm == "bc" and not restored:'),
        ('    rows = []\n', '    rows = list(saved_rows)\n'),
        ('        del make_policy\n', '        del make_policy\n'
         '        if rows and rows[-1]["step"] == step:\n            return\n'),
        ('                   elapsed_sec=time.monotonic() - started, bc_sec=bc_time)',
         '                   elapsed_sec=elapsed + time.monotonic() - started, bc_sec=bc_time)'),
        ('        with (args.output / "metrics.csv").open("w") as f:\n'
         '            writer = csv.DictWriter(f, fieldnames=list(row))\n'
         '            writer.writeheader()\n'
         '            writer.writerows(rows)\n', ''),
        ('        print(json.dumps(row), flush=True)', '        temporary = args.output / "metrics.tmp"\n'
         '        with temporary.open("w") as file:\n'
         '            writer = csv.DictWriter(file, fieldnames=list(row))\n'
         '            writer.writeheader()\n'
         '            writer.writerows(rows)\n'
         '        temporary.replace(args.output / "metrics.csv")\n'
         '        print(json.dumps(row), flush=True)'),
    ), bind=bind, resume=args.resume_s19, restored=previous is not None, saved_rows=rows,
       elapsed=elapsed, recorded_bc_sec=recorded_bc_sec)
    with patch.object(historical.train, 'train', epoch_training), patch.object(sys, 'argv', [sys.argv[0], *command]):
        entry()
    if store.path.exists():
        store.path.unlink()


if __name__ == '__main__':
    main()
