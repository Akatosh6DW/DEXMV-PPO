"""Persist paired initial states while replaying the exact S14 recovery evaluator."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch

import jax
import numpy as np

import evaluate_s14 as historical
from s13_runtime import write_csv, write_json
from s19_ppo_resume import instrument


def save_config(path, config):
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(config)):
        raise ValueError(f'Interrupted evaluation used a different S14 protocol: {path}')
    write_json(path, config)


def save_rows(path, rows):
    temporary = path.with_suffix('.tmp')
    write_csv(temporary, rows)
    temporary.replace(path)


def load_rows(output, seeds, conditions):
    path = output/'metrics.csv'
    if not path.exists():
        return []
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    observed = [row['condition'] for row in rows]
    if observed != conditions[:len(observed)]:
        raise ValueError(f'Partial S14 evaluation has an unexpected condition sequence: {path}')
    for row in rows:
        condition = row['condition']
        counts = json.loads((output/f'{condition}_episodes.json').read_text())
        if [r['seed'] for r in counts] != seeds:
            raise ValueError(f'Saved cases differ from the test population: {path}')
        with np.load(output/f'{condition}_initial.npz', allow_pickle=False) as initial:
            if initial['seeds'].tolist() != seeds or not np.isfinite(initial['qpos']).all():
                raise ValueError(f'Saved S14 resets differ from the test population: {path}')
    return [{k: v if k == 'condition' else float(v) for k, v in row.items()} for row in rows]


def main():
    parser = ArgumentParser(add_help=False)
    parser.add_argument('--resume', action='store_true')
    options, rest = parser.parse_known_args()
    if jax.default_backend() != 'cpu':
        raise ValueError('Paired S19 evaluation requires the common CPU interpreter')
    entry, _ = instrument(historical.main, (
        ('args.output.mkdir(parents=True, exist_ok=False)', 'args.output.mkdir(parents=True, exist_ok=resume)'),
        ('sources.mkdir()', 'sources.mkdir(exist_ok=resume)'),
        ('write_json(args.output / "config.json", dict(', 'save_config(args.output / "config.json", dict('),
        ('    rows = []\n', '    rows = load_rows(args.output, seeds, args.conditions)\n'),
        ('    for condition in args.conditions:\n', '    completed = {r["condition"] for r in rows}\n'
         '    for condition in args.conditions:\n        if condition in completed:\n            continue\n'),
        ('        _, trace = jax.device_get(runner.evaluator',
         '        initial, trace = jax.device_get(runner.evaluator'),
        ('        write_json(args.output / f"{condition}_episodes.json", episodes)',
         '        if not np.isfinite(initial).all() or len(initial) != len(seeds):\n'
         '            raise ValueError("Invalid S14 initial-state evidence")\n'
         '        np.savez_compressed(args.output / f"{condition}_initial.npz", seeds=seeds, qpos=initial)\n'
         '        write_json(args.output / f"{condition}_episodes.json", episodes)'),
    ), resume=options.resume, save_config=save_config, load_rows=load_rows, write_csv=save_rows)
    with patch.object(sys, 'argv', [sys.argv[0], *rest]):
        entry()


if __name__ == '__main__':
    main()
