"""Reproduce the C09 matched reset curriculum and its open-start control."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/'artifacts/orca_benchmark_suite'
HISTORY = STUDY/'S16/C09_matched_curriculum'
OUTPUT = STUDY/'S19/S15/S16_repeats'
DEFAULT_FIT = STUDY/'S19/S14/map_R1/fit.json'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows_for(series):
    with (HISTORY/'curves.csv').open() as stream:
        recorded = 'Curriculum' if series == 'Wide approach' else series
        rows = {int(row['stage']): row for row in csv.DictReader(stream) if row['series'] == recorded}
    if set(rows) != {1, 2, 3}:
        raise ValueError('Incomplete C09 stage plan')
    if series == 'Wide approach':
        name = 'S16_C03_approach_s170101'
        config = json.loads((STUDY/'S15'/name/'run_config.json').read_text())
        geometry = config['geometry_curriculum']
        low, high = geometry['reset_fractions']
        if (geometry['reset_stage'] != 'approach' or geometry['cumulative_online_budget'] != 40_960
                or (low, high) != (.45, .85)):
            raise ValueError('Historical C03 approach protocol changed')
        return [rows[1], dict(run=name, training_reset='approach', lower_fraction=str(low), upper_fraction=str(high))]
    return [rows[i] for i in sorted(rows)]


def run(series, arm, fit):
    parent = None
    cumulative = 0
    for row in rows_for(series):
        historical = STUDY/'S15'/row['run']
        config = json.loads((historical/'run_config.json').read_text())
        output = (OUTPUT if arm == 'ppo' else OUTPUT/arm)/row['run']
        stage = row['training_reset']
        if config['geometry_curriculum']['reset_stage'] != stage or config['method'] != 'ppo':
            raise ValueError('The archived reset protocol differs from the curriculum table')
        method = 'ppo' if arm == 'ppo' else 'residual'
        common = ['--stage', 'base', '--method', method, '--output', str(output), '--reset-stage', stage]
        if arm == 'recovery':
            common += ['--fit', str(fit), '--map-mode', 'recovery']
        for key in ('steps', 'evals', 'eval_count', 'eval_start', 'seed', 'learning_rate', 'std',
                    'pad_shaping', 'height_weight'):
            common.extend(('--'+key.replace('_', '-'), str(config[key])))
        common += ['--critic-lr', str(config['s15']['critic_lr'])]
        if stage != 'open':
            common += ['--geometry-probe', str(STUDY/'S16/C01_thumb_height')]
        if stage == 'approach':
            common += ['--approach-reset-range', row['lower_fraction'], row['upper_fraction']]
        if parent is not None:
            common += ['--curriculum-parent', str(parent)]
        if (output/'summary.json').is_file():
            summary = json.loads((output/'summary.json').read_text())
        else:
            if output.exists():
                if not (output/'s19_resume.json').exists():
                    raise ValueError(f'Training interrupted before the first checkpoint: {output}')
                common.append('--resume')
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.with_suffix('.log').open('a') as log:
                subprocess.run([sys.executable, ROOT/'scripts/train_s19_s15.py', *common],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            summary = json.loads((output/'summary.json').read_text())
        cumulative += config['steps']
        actual = json.loads((output/'run_config.json').read_text())
        meta = actual['geometry_curriculum']
        reference = (fit.with_name('recovery_reference.npz') if arm == 'recovery'
                     else STUDY/'S14/contact_v2_inputs/reference.npz')
        if (summary['status'] != 'completed' or summary['final_step'] != config['steps']
                or actual['method'] != method or actual['reference_sha256'] != digest(reference)
                or meta['reset_stage'] != stage or meta['cumulative_online_budget'] != cumulative
                or meta['reset_fractions'] != [float(row['lower_fraction']), float(row['upper_fraction'])]
                or meta['evaluation_resets'] != 'open'
                or meta['parent_sha256'] != (digest(parent) if parent is not None else None)):
            raise ValueError(f'New stage does not reproduce the parent and cumulative budget: {output}')
        parent = output/f"step_{summary['final_step']:09d}/params.pkl"
        print(arm, series, row['run'], cumulative, summary['success30'], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--series', choices=('curriculum', 'open', 'approach-wide'),
                        nargs='+', default=('curriculum', 'open'))
    parser.add_argument('--arm', choices=('ppo', 'residual', 'recovery'), nargs='+', default=('ppo',))
    parser.add_argument('--fit', type=Path, default=DEFAULT_FIT)
    args = parser.parse_args()
    if 'recovery' in args.arm and not args.fit.is_file():
        parser.error('The R1 arm requires the frozen contact_v2 reference fit')
    manifest = json.loads((HISTORY/'provenance.json').read_text())
    for path, expected in manifest['source_sha256'].items():
        if digest(ROOT/path) != expected:
            raise ValueError(f'Original curriculum evidence changed: {path}')
    for arm in args.arm:
        for series in args.series:
            names = {'curriculum': 'Curriculum', 'open': 'Open-start control', 'approach-wide': 'Wide approach'}
            run(names[series], arm, args.fit.resolve())


if __name__ == '__main__':
    main()
