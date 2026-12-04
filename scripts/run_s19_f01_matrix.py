"""Run matched F01 PPO with the original and recovery-ranked BC datasets."""

from argparse import ArgumentParser
import csv
from itertools import product
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from analyze_orca_comparison import summarize
from run_s19_f01_dataset import F01, ORIGINAL_DATA, archive_plan
from run_s19_guidance_history import PLAYGROUND, ROOT, digest, read, save


STEPS = list(range(0, 1310721, 81920))
TRAINER = ROOT/'scripts/s19_f01_train_entry.py'
EVALUATOR = ROOT/'scripts/evaluate_orca_policy.py'


def launch(script, options, log):
    command = [sys.executable, '-u', str(script), *map(str, options)]
    print('START', ' '.join(command), flush=True)
    with log.open('a') as stdout:
        subprocess.run(command, cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(PLAYGROUND)),
                       stdout=stdout, stderr=subprocess.STDOUT, check=True)


def complete(folder):
    if not (folder/'metrics.csv').is_file():
        return False
    with (folder/'metrics.csv').open() as file:
        observed = [int(row['step']) for row in csv.DictReader(file)]
    return observed == STEPS and all((folder/f'step_{step:09d}'/'params.pkl').is_file() and
                                      (folder/f'step_{step:09d}'/'episodes.json').is_file()
                                      for step in STEPS)


def train(root, label, seed, dataset, backend):
    arm = 'scratch' if label == 'scratch' else 'bc'
    folder = root/f'{label}_seed{seed}'
    if not complete(folder):
        resume = (folder/'immutable_recipe.json').is_file()
        if folder.exists() and not resume:
            folder.rename(folder.with_name(f'{folder.name}.interrupted.{time.time_ns()}'))
        command = ['--arm', arm, '--seed', seed, '--steps', 1310720, '--evals', 17, '--eval-start', 1000,
                   '--eval-count', 16, '--learning-rate', '3e-5', '--init-std', '.7', '--confirmatory',
                   '--dataset', dataset, '--output', folder, '--bc-steps', 2000,
                   '--demo-weight', 0 if arm == 'scratch' else 1000]
        if resume:
            command.append('--resume-s19')
        launch(TRAINER, command, root/f'{folder.name}.log')
    config = read(folder/'run_config.json')
    archive = F01/f'{arm}_seed{seed}'
    native = read(archive/'run_config.json')
    keys = ('arm', 'seed', 'steps', 'evals', 'eval_start', 'eval_count', 'learning_rate', 'init_std',
            'bc_steps', 'demo_weight', 'confirmatory', 'model_sha256')
    if (any(config[k] != native[k] for k in keys)
            or read(folder/'env_config.json') != read(archive/'env_config.json')
            or read(folder/'immutable_recipe.json')['backend'] != backend
            or (arm == 'bc' and config['dataset_sha256'] != digest(dataset)) or not complete(folder)):
        raise ValueError(f'F01 replay differs from the historical recipe at {folder}')
    curve = summarize(folder)
    best = max(curve['rows'], key=lambda r: (r['success30'], r['mean_hold'], -r['step']))
    curve['selected_step'] = int(best['step'])
    save(folder/'training_summary.json', curve)
    return folder, curve


def independent(folder, step):
    checkpoint = folder/f'step_{step:09d}'
    dest = folder/f'heldout_step_{step:09d}'
    if not (dest/'report.json').is_file():
        if dest.exists():
            dest.rename(dest.with_name(f'{dest.name}.interrupted.{time.time_ns()}'))
        launch(EVALUATOR, [checkpoint, '--output', dest, '--seed-start', 2000, '--count', 32],
               folder/f'{dest.name}.log')
    evidence = read(dest/'report.json')
    if (Path(evidence['checkpoint']) != checkpoint or evidence['seeds'] != list(range(2000,2032))
            or not evidence['independent_counter_matches'] or not evidence['no_auto_reset']):
        raise ValueError(f'F01 held-out provenance differs at {dest}')
    with np.load(dest/'trajectories.npz', allow_pickle=False) as trace:
        valid = trace['independent_valid']
        hold = np.zeros(len(valid), dtype=int)
        best = hold.copy()
        for frame in valid.T:
            hold = np.where(frame, hold+1, 0)
            best = np.maximum(best, hold)
        np.testing.assert_allclose(best*.05, evidence['hold_sec'], rtol=0, atol=1e-4)
        success = best >= 600
        np.testing.assert_allclose(float(success.mean()), evidence['success30'], rtol=0, atol=1e-10)
    return dict(step=step, checkpoint_sha256=digest(checkpoint/'params.pkl'),
                successes=int(success.sum()), success30=success.tolist())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    args = parser.parse_args()
    root = args.output.resolve()
    plan = archive_plan()
    generated = root/'R1_demos'
    evidence = read(root/'demonstration_yield.json')
    dataset = generated/'trajectories.npz'
    with np.load(dataset, allow_pickle=False) as data:
        if (data['obs'].shape != (plan['selected_demo_count'], 800, 95)
                or data['action'].shape != (plan['selected_demo_count'], 800, 17)
                or evidence['recovery_accepted'] != plan['selected_demo_count']):
            raise ValueError('F01 requires the original demonstration count and observation/action shapes')
    path = root/'matrix'
    path.mkdir(exist_ok=True)
    backend = subprocess.check_output([sys.executable, '-c', 'import jax; print(jax.default_backend())'],
                                      text=True).strip()
    if backend != args.backend:
        raise RuntimeError(f'F01 selected backend {args.backend}, but JAX is using {backend}')
    save(path/'protocol.json', dict(plan, mapped_dataset_sha256=digest(dataset),
                                    original_dataset_sha256=digest(ORIGINAL_DATA),
                                    trainer_sha256=digest(TRAINER), evaluator_sha256=digest(EVALUATOR),
                                    backend=backend),
         freeze=True)
    result = {}
    for seed, arm in product(range(5), ('mapped_bc', 'bc', 'scratch')):
        folder, curve = train(path, arm, seed, dataset if arm == 'mapped_bc' else ORIGINAL_DATA, backend)
        replays = {kind: independent(folder, step) for kind, step in
                   (('selected', curve['selected_step']), ('terminal', STEPS[-1]))}
        result[folder.name] = dict(training=curve, heldout=replays)
        save(path/'progress.json', result)
    pairs = []
    for seed, control in product(range(5), ('bc', 'scratch')):
        mapped, old = result[f'mapped_bc_seed{seed}'], result[f'{control}_seed{seed}']
        pairs.append(dict(seed=seed, control=control,
                          mapped_80_onset_step=mapped['training']['convergence_onset_step'],
                          baseline_80_onset_step=old['training']['convergence_onset_step'],
                          mapped_80_confirmed_step=mapped['training']['convergence_confirmed_step'],
                          baseline_80_confirmed_step=old['training']['convergence_confirmed_step'],
                          auc_difference=mapped['training']['normalized_auc']-old['training']['normalized_auc'],
                          selected_delta=mapped['heldout']['selected']['successes']-old['heldout']['selected']['successes'],
                          terminal_delta=mapped['heldout']['terminal']['successes']-old['heldout']['terminal']['successes']))
    save(path/'comparison.json', dict(training_and_heldout=result, paired_effects=pairs))


if __name__ == '__main__':
    main()
