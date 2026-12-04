"""Replay the S13 diagnostic stages with frozen S19 controller checkpoints."""

from argparse import ArgumentParser
import csv
from importlib import import_module
import json
from pathlib import Path
import sys
from time import time_ns
from unittest.mock import patch

from s13_runtime import ROOT, OUT as ARCHIVE, Runtime, digest
from s19_ppo_resume import instrument


SUITE = ROOT/'artifacts/orca_benchmark_suite'
OUTPUT = SUITE/'S19/S13'
RUNS = {
    'S07': SUITE/'S19/S07/recovery_R1_exact',
    'S08': SUITE/'S19/S08/repeats/s8501/recovery_R1',
}
TRAINING_SEEDS = {'S07': 7101, 'S08': 8501}
BASE_STAGES = {'E0': 'run_s13_e0', 'E1': 'run_s13_e1',
               'E2': 'run_s13_e2', 'E2_validation': 'run_s13_e2_validation'}
EXTENSIONS = ('E1_push_extension', 'E1_push_extension2', 'E1_push_extension3', 'E1_push_extension4')


def selected_controller(task, run):
    config = json.loads((run/'run_config.json').read_text())
    summary = json.loads((run/'summary.json').read_text())
    source = SUITE/task/'inputs'
    fit_path = SUITE/'S19'/task/'map_R1/fit.json'
    fit = json.loads(fit_path.read_text())
    reference = Path(config['reference'])
    if (config['seed'] != TRAINING_SEEDS[task] or config['method'] != 'residual'
            or config['task'] != task or summary['status'] != 'completed'
            or summary['final_step'] != config['steps']
            or config['model_sha256'] != digest(source/'model.xml')
            or fit['source_sha256'] != digest(source/'reference.npz')
            or fit['methods']['recovery']['ref_sha256'] != digest(reference)
            or config['reference_sha256'] != digest(reference)):
        raise ValueError(f'Run differs from the frozen task and recovery map: {run}')
    with (run/'metrics.csv').open() as stream:
        rows = [row for row in csv.DictReader(stream) if int(row['step']) > 0]
    chosen = max(rows, key=lambda r: (float(r['success30']), float(r['pad_hold_sec']), int(r['step'])))
    step = int(chosen['step'])
    directory = run/f'step_{step:09d}'
    checkpoint = directory/'params.pkl'
    development = json.loads((directory/'episodes.json').read_text())
    if ([r['seed'] for r in development] != config['eval_seeds']
            or sum(r['success30'] for r in development)/len(development) != float(chosen['success30'])):
        raise ValueError(f'The selection score differs from development cases: {directory}')
    return dict(training_seed=config['seed'], selected_step=step, checkpoint=str(checkpoint.resolve()),
                checkpoint_sha256=digest(checkpoint), reference=str(reference.resolve()),
                reference_sha256=digest(reference), model_sha256=config['model_sha256'],
                fit_sha256=digest(fit_path), metrics_sha256=digest(run/'metrics.csv'))


def mapped_runtime(bindings):
    def controls(task, seed, method):
        binding = bindings[task]
        reference, weight = map(Path, (binding['reference'], binding['checkpoint']))
        if (seed != binding['training_seed'] or digest(reference) != binding['reference_sha256']
                or digest(weight) != binding['checkpoint_sha256']):
            raise ValueError(f'Mapped policy binding changed: {task}')
        return (weight if method == 'residual' else None), reference

    initialize, _ = instrument(Runtime.__init__, (
        ('    selected = json.loads((folder / "selection.json").read_text())["selected"]\n'
         '    self.checkpoint = None\n'
         '    if method != "reference":\n'
         '        entry = selected[f"{method}_s{self.seed}"]\n'
         '        self.checkpoint = Path(entry["checkpoint"])\n'
         '        if digest(self.checkpoint) != entry["sha256"]:\n'
         '            raise ValueError("Checkpoint differs from frozen selection")\n',
         '    self.checkpoint, reference = controls(task, self.seed, method)\n'),
        ('folder/"inputs/reference.npz", pad_shaping=2., height_weight=5.)',
         'reference, pad_shaping=2., height_weight=5.)'),
        ('teacher, _ = load_reference(folder/"inputs/reference.npz", env._lowers, env._uppers,',
         'teacher, _ = load_reference(reference, env._lowers, env._uppers,'),
        ('reference_sha256=digest(folder/"inputs/reference.npz"),', 'reference_sha256=digest(reference),'),
    ), controls=controls)

    def create(task, method='residual', **settings):
        if method in ('guided', 'bc'):
            return Runtime(task, method, **settings)
        runtime = Runtime.__new__(Runtime)
        initialize(runtime, task, method, **settings)
        runtime.identity.update(mapping='recovery_R1', fit_sha256=bindings[task]['fit_sha256'])
        return runtime

    return create


def stage_command(stage, directory):
    if stage in BASE_STAGES:
        return import_module(BASE_STAGES[stage]), ['--output', str(directory)]
    grid = json.loads((ARCHIVE/stage/'grid.json').read_text())
    seeds = grid['seeds']
    if seeds != list(range(seeds[0], seeds[0]+len(seeds))):
        raise ValueError(f'Unexpected noncontiguous historical seed block: {stage}')
    return import_module('run_s13_disturbance_sweep'), [
        '--output', str(directory), '--tasks', *grid['tasks'], '--pushes', *map(str, grid['pushes']),
        '--frictions', *map(str, grid['frictions']), '--seed-start', str(seeds[0]), '--seeds', str(len(seeds))]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=(*BASE_STAGES, *EXTENSIONS), required=True)
    args = parser.parse_args()
    directory = OUTPUT/args.stage
    module, argv = stage_command(args.stage, directory)
    bindings = {task: selected_controller(task, run) for task, run in RUNS.items()}
    plan = dict(stage=args.stage, original_recipe_sha256=digest(Path(module.__file__)),
                archived_disturbance_protocol_sha256=digest(ARCHIVE/'E1/disturbance_protocol.yaml'),
                source_sha256=digest(Path(__file__)), bindings=bindings,
                selection='positive development checkpoints: strict success, mean pad hold, latest')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plan_path = OUTPUT/f'{args.stage}_controller_plan.json'
    text = json.dumps(plan, indent=2)+'\n'
    if plan_path.exists() and plan_path.read_text() != text:
        raise ValueError(f'Frozen controller plan changed: {plan_path}')
    if (directory/'summary.json').is_file():
        if not plan_path.exists():
            raise ValueError(f'Result lacks controller provenance: {directory}')
        print('EXISTING', directory, flush=True)
        return
    if not plan_path.exists():
        plan_path.write_text(text)
    if directory.exists():
        preserved = directory.with_name(f'{directory.name}.partial.{time_ns()}')
        directory.rename(preserved)
        print('PRESERVED', preserved, flush=True)
    with (patch.object(module, 'Runtime', mapped_runtime(bindings)),
          patch.object(sys, 'argv', [str(module.__file__), *argv])):
        module.main()


if __name__ == '__main__':
    main()
