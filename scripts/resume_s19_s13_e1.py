"""Resume the original S13 E1 calibration grid from complete episodes."""

from argparse import ArgumentParser
from fcntl import LOCK_EX, flock
from gc import collect
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import jax

import run_s13_e1 as grid
import run_s19_s13 as study
import s13_runtime
from s19_ppo_resume import instrument


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    s13_runtime.write_json(temporary, value)
    temporary.replace(path)


def episode_runner(directory, sources, simulate):
    def run_episode(runtime, seed, std=0.):
        binding = dict(controller=runtime.identity, seed=int(seed), std=float(std), sources=sources)
        key = sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
        path = directory/f'{key}.json'
        if path.is_file():
            saved = json.loads(path.read_text())
        else:
            metrics, trace, captures = simulate(runtime, seed, std)
            if captures:
                raise ValueError('The E1 calibration does not request snapshots')
            saved = dict(binding=binding, metrics=metrics, trace=trace)
        metrics, trace = saved['metrics'], saved['trace']
        if (saved['binding'] != binding or not trace or len(trace) != metrics['eval_control_steps']
                or metrics['physics_substeps'] != len(trace)*runtime.identity['substeps']
                or metrics['eval_seed'] != seed or metrics['std'] != std
                or metrics['task'] != runtime.task or metrics['method'] != runtime.method):
            raise ValueError(f'Incomplete or inconsistent E1 episode at {path}')
        if not path.is_file():
            write_json(path, saved)
        return metrics, trace, {}

    return run_episode


def release():
    jax.clear_caches()
    collect()


def resumable_grid(original, run_episode):
    return instrument(original, (
        ('a.output.mkdir(parents=True,exist_ok=False)', 'a.output.mkdir(parents=True,exist_ok=True)'),
        ('        for name,kwargs in conditions[1:]:\n',
         '            del runtime\n            release()\n        for name,kwargs in conditions[1:]:\n'),
        ('    write_json(a.output/"summary.json",',
         '            del runtime\n            release()\n    write_json(a.output/"summary.json",'),
    ), episode=run_episode, release=release, write_json=write_json)[0]


def main():
    ArgumentParser(description=__doc__).parse_args()
    study.OUTPUT.mkdir(parents=True, exist_ok=True)
    directory = study.OUTPUT/'E1'
    sources = {Path(module.__file__).name: s13_runtime.digest(module.__file__)
               for module in (grid, study, s13_runtime)}
    sources[Path(__file__).name] = s13_runtime.digest(__file__)

    def run_grid():
        resumable_grid(original, episode_runner(directory/'episode_commits', sources, grid.episode))()

    original = grid.main
    run_registered = instrument(study.main, (
        ('    if directory.exists():\n', "    if directory.exists() and args.stage != 'E1':\n"),
    ))[0]
    with (directory.with_suffix('.lock').open('a') as lock,
          patch.object(grid, 'main', run_grid),
          patch.object(sys, 'argv', [str(study.__file__), '--stage', 'E1'])):
        flock(lock, LOCK_EX)
        run_registered()


if __name__ == '__main__':
    main()
