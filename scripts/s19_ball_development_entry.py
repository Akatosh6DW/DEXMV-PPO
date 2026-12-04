"""Apply the S19 video mapping to the original short-budget ball driver."""

from argparse import ArgumentParser
import csv
from pathlib import Path
import sys
from unittest.mock import patch

import train_s17_ball as legacy
from run_s19_guidance_history import digest, read, save
from s19_ball_worker import make_sim
from s19_ppo_resume import EpochStore, implementation, instrument
from train_s19_ball import MappedBallEnv, resolve_mapping


def main():
    parser = ArgumentParser(add_help=False)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--material', choices=('rigid', 'soft'), required=True)
    parser.add_argument('--mapping', choices=('original', 'recovery'), required=True)
    parser.add_argument('--resume', action='store_true')
    args, command = parser.parse_known_args()
    if legacy.jax.default_backend() != 'cpu':
        raise RuntimeError('Legacy S17 replay requires the registered CPU runner')

    def flag(name):
        return command[command.index(name)+1] if name in command else None

    output = Path(flag('--output'))
    mapping = resolve_mapping(args.material, args.fit, args.mapping, 0)
    optimizer, optimizer_sha256 = implementation()
    checkpoint = flag('--checkpoint')
    dataset = flag('--dataset')
    parent = None
    if checkpoint:
        parent = read(Path(checkpoint).parent.parent/'s19_resume.json')
        if parent['mapping'] != mapping:
            raise ValueError('The parent must use the same material and mapping')
    phase_retargeted = mapping['candidate'] and flag('--method') == 'bc'
    if phase_retargeted:
        if dataset and '--bc-phase-only' in command:
            proof = read(Path(dataset).with_suffix('.json'))
            if (proof['dataset_sha256'] != digest(Path(dataset))
                    or proof['fit_sha256'] != mapping['fit_sha256'] or proof['mapping'] != mapping['mapping']):
                raise ValueError('The phase-only demonstrations do not carry the frozen S19 targets')
        elif not parent or not parent.get('phase_bc_retargeted'):
            raise ValueError('Mapped BC requires the matched phase-only labels or a matching parent')
    elif mapping['candidate'] and flag('--method') not in ('reference', 'residual'):
        raise ValueError('A nonzero video mapping requires a reference controller')
    recipe = dict(command=command, mapping=mapping, checkpoint_sha256=digest(Path(checkpoint)) if checkpoint else None,
                  dataset_sha256=digest(Path(dataset)) if dataset else None,
                  optimizer_sha256=optimizer_sha256, driver_sha256=digest(Path(legacy.__file__)),
                  entry_sha256=digest(Path(__file__)))
    if phase_retargeted:
        recipe['phase_bc_retargeted'] = True
    manifest = output/'s19_resume.json'
    metrics = output/'metrics.csv'
    store = EpochStore(output/'ppo_state.pkl', recipe)
    records = []
    previous = None
    if args.resume:
        if read(manifest) != recipe:
            raise ValueError('Legacy S17 input or checkpoint identity changed before resume')
        previous = store.load() if store.path.exists() else None
        if metrics.is_file():
            with metrics.open() as stream:
                records = [dict({k:float(v) for k,v in row.items()}, step=int(row['step']))
                           for row in csv.DictReader(stream)]
        horizon = int(flag('--steps'))
        interval = horizon//(int(flag('--evals'))-1) if horizon else 1
        last = previous[1] if previous else 0
        expected = list(range(0,last+1,interval))
        if [row['step'] for row in records] not in (expected, expected[:-1]):
            raise ValueError('Legacy S17 metrics are inconsistent with the committed optimizer state')

    def freeze_recipe():
        save(manifest, recipe, freeze=True)

    def simulator(plan, **physics):
        return make_sim(plan, physics, mapping['mapping'])

    def environment(config, workers):
        return MappedBallEnv(dict(config, mapping=mapping['mapping']), workers)

    def checkpointed(**kwargs):
        return optimizer(**kwargs, s19_restore=previous, s19_commit=store.save)

    entry, _ = instrument(legacy.main, (
        ('a.output.mkdir(parents=True, exist_ok=False)',
         'a.output.mkdir(parents=True, exist_ok=resuming)\n    freeze_recipe()'),
        ('    records = []\n', '    records = list(previous_records)\n'),
        ('        number = int(step)\n',
         '        number = int(step)\n        if records and records[-1]["step"] == number:\n            return\n'),
        ('        directory.mkdir(exist_ok=False)', '        directory.mkdir(exist_ok=resuming)'),
        ('        with (a.output/"metrics.csv").open("w") as stream:',
         '        temporary = a.output/"metrics.tmp"\n        with temporary.open("w") as stream:'),
        ('        print("EVAL", json.dumps(row), flush=True)',
         '        temporary.replace(a.output/"metrics.csv")\n        print("EVAL", json.dumps(row), flush=True)'),
        ('    save_json(a.output/"summary.json",', '    save_summary(a.output/"summary.json",'),
    ), BallGrasp=simulator, OrcaBallEnv=environment, resuming=args.resume, freeze_recipe=freeze_recipe,
       previous_records=records, save_summary=save)
    with patch.object(legacy.train, 'train', checkpointed), patch.object(sys, 'argv', [sys.argv[0], *command]):
        entry()


if __name__ == '__main__':
    main()
