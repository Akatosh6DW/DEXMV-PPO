"""Use the original three-way trainer with compact traces and restartable PPO."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import train_orca_residual as historical
from s19_guidance_scoring import TRACE_FIELDS
from s19_ppo_resume import EpochStore, implementation, instrument


def evaluator():
    return instrument(historical.make_evaluator, (
        ('    keys = jax.vmap(jax.random.PRNGKey)(jp.asarray(seeds, dtype=jp.int32))',
         '    keys = None if seeds is None else jax.vmap(jax.random.PRNGKey)(jp.asarray(seeds, dtype=jp.int32))'),
        ('    def evaluate(params):', '    def evaluate(params, reset_keys=keys):'),
        ('            return jax.lax.scan(step, (state, jp.bool_(True)), None, length=800)[1]',
         '            trace = jax.lax.scan(step, (state, jp.bool_(True)), None, length=800)[1]\n'
         '            return dict(trace, initial_qpos=state.data.qpos)'),
        ('        return jax.vmap(episode)(keys)', '        return jax.vmap(episode)(reset_keys)'),
    ))[0]


def tested_train(output, expected_shape, command, resume):
    optimizer, optimizer_hash = implementation()
    model = historical.ROOT/f'artifacts/orca_residual/models/{expected_shape}.xml'
    dependencies = tuple(Path(historical.__file__).with_name(name) for name in (
        'train_orca_residual.py', 'orca_residual_env.py', 'orca_benchmark_env.py',
        'orca_residual_controls.py', 'orca_residual_metrics.py', 'train_orca_comparison.py'))
    flags = dict(argument.split('=', 1) for argument in command if '=' in argument)
    inputs = [Path(flags['--reference'])]
    if '--dataset' in flags:
        inputs.append(Path(flags['--dataset']))
    recipe = dict(command=command, optimizer_sha256=optimizer_hash,
                  sha256={str(p): sha256(p.read_bytes()).hexdigest()
                          for p in (*dependencies, model, *inputs, Path(__file__))})
    manifest = output/'s19_resume_recipe.json'
    metrics = output/'metrics.csv'
    store = EpochStore(output/'ppo_state.pkl', recipe)
    rows = []
    previous = None
    if resume:
        if json.loads(manifest.read_text()) != recipe:
            raise ValueError('Original three-way training inputs changed before resume')
        previous = store.load() if store.path.exists() else None
        if metrics.exists():
            with metrics.open() as file:
                rows = [dict({k: float(v) for k, v in row.items()}, step=int(row['step']))
                        for row in csv.DictReader(file)]
        interval = int(flags['--steps']) // (int(flags['--evals'])-1)
        last = previous[1] if previous is not None else 0
        expected = list(range(0,last+1,interval))
        if [r['step'] for r in rows] not in (expected, expected[:-1]):
            raise ValueError('PPO optimizer state and completed curve rows disagree')

    def checkpointed(**kwargs):
        return optimizer(**kwargs, s19_restore=previous, s19_commit=store.save)

    def freeze_inputs():
        if not resume:
            manifest.write_text(json.dumps(recipe, indent=2)+'\n')

    entry, _ = instrument(historical.main, (
        ('args.output.mkdir(parents=True, exist_ok=False)',
         'args.output.mkdir(parents=True, exist_ok=resume)\n    freeze_inputs()'),
        ('    sources.mkdir()', '    sources.mkdir(exist_ok=resume)'),
        ('    rows = []\n', '    rows = list(previous_rows)\n'),
        ('        del make_policy\n', '        del make_policy\n'
         '        if rows and rows[-1]["step"] == step:\n            return\n'),
        ('        checkpoint.mkdir(exist_ok=False)', '        checkpoint.mkdir(exist_ok=resume)'),
        ('        np.savez_compressed(checkpoint/"trajectories.npz", **result)',
         '        np.savez_compressed(checkpoint/"trajectories.npz", '
         '**{key: result[key] for key in compact_fields})'),
        ('        with (args.output/"metrics.csv").open("w") as f:\n'
         '            writer = csv.DictWriter(f, fieldnames=list(row))\n'
         '            writer.writeheader()\n'
         '            writer.writerows(rows)\n', ''),
        ('        print(json.dumps(row), flush=True)',
         '        temporary = args.output/"metrics.tmp"\n'
         '        with temporary.open("w") as f:\n'
         '            writer = csv.DictWriter(f, fieldnames=list(row))\n'
         '            writer.writeheader()\n'
         '            writer.writerows(rows)\n'
         '        temporary.replace(args.output/"metrics.csv")\n'
         '        print(json.dumps(row), flush=True)'),
        ('    (args.output/"summary.json").write_text(json.dumps(summary, indent=2))',
         '    temporary = args.output/"summary.tmp"\n'
         '    temporary.write_text(json.dumps(summary, indent=2))\n'
         '    temporary.replace(args.output/"summary.json")'),
    ), resume=resume, previous_rows=rows, compact_fields=TRACE_FIELDS, freeze_inputs=freeze_inputs,
       make_evaluator=evaluator())
    with patch.object(historical.train, 'train', checkpointed), patch.object(sys, 'argv', [sys.argv[0], *command]):
        entry()
    if store.path.exists():
        store.path.unlink()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--resume-s19', action='store_true')
    args, command = parser.parse_known_args()
    flags = dict(argument.split('=', 1) for argument in command if '=' in argument)
    if not all(k in flags for k in ('--output', '--shape', '--steps', '--evals', '--reference')):
        parser.error('Required trainer options must use --key=value syntax')
    tested_train(Path(flags['--output']), flags['--shape'], command, args.resume_s19)


if __name__ == '__main__':
    main()
