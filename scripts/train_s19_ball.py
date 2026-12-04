"""Run the frozen S17 PPO recipe with an S19 mapping in both physics paths."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from threading import RLock
from unittest.mock import patch

import numpy as np

from s12_physics_pool import PhysicsPool
from s19_ball_recovery_labels import MAPPINGS
from s19_ball_worker import MappedBallWorker
from s19_ppo_resume import EpochStore, implementation, instrument
import train_s17_formal as formal
import train_s17_ball as ball


WORKER = Path(__file__).with_name('s19_ball_worker.py')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class MappedBallPhysics(ball.NativeBallPhysics):
    def __init__(self, config, workers):
        self.worker = MappedBallWorker(config)
        self.model = self.worker.sim.model
        self.lock = RLock()
        self.pool = PhysicsPool(config, workers, WORKER) if workers else None
        example = self.single('reset', np.array([0], np.uint32))
        self.output_spec = ball.jax.tree.map(lambda x: ball.jax.ShapeDtypeStruct(x.shape, x.dtype), example)


class MappedBallEnv(ball.OrcaBallEnv):
    def __init__(self, config, workers):
        ball.mjx_env.MjxEnv.__init__(self, ball.config_dict.ConfigDict(
            dict(ctrl_dt=ball.DT, sim_dt=config['physics']['timestep'])))
        self.native = MappedBallPhysics(config, workers)


def resolve_mapping(material, fit, mode, candidate):
    source = digest(formal.PLAN)
    if fit is not None:
        record = json.loads(fit.read_text())
        if record['source_sha256'] != source or record['version'] != 'S19-ball-map-1':
            raise ValueError('Fit does not match the frozen S17 ball source')
        context = f'{material}_s17'
        candidate = record['methods'][mode]['by_context'][context]
        if tuple(record['methods'][mode]['mapping'][context]) != MAPPINGS[candidate]:
            raise ValueError('Fit mapping values differ from the recorded candidate')
    return dict(material=material, candidate=candidate, mapping=list(MAPPINGS[candidate]), mode=mode,
                fit=str(fit) if fit else None, fit_sha256=digest(fit) if fit else None,
                source_sha256=source, worker_sha256=digest(WORKER))


def main():
    parser = ArgumentParser(add_help=False)
    parser.add_argument('--fit', type=Path)
    parser.add_argument('--map-mode', choices=('original', 'fixed', 'nominal', 'recovery'), default='recovery')
    parser.add_argument('--candidate', type=int, choices=range(len(MAPPINGS)))
    parser.add_argument('--resume', action='store_true')
    options, remaining = parser.parse_known_args()

    if '--help' in remaining or '-h' in remaining:
        print('S19 options: --fit PATH --map-mode MODE or --candidate ID. Remaining options follow S17.')
        with patch.object(sys, 'argv', [sys.argv[0], *remaining]):
            formal.main()
        return
    capture = ArgumentParser(add_help=False)
    capture.add_argument('--material', choices=('soft', 'rigid'), required=True)
    capture.add_argument('--method', choices=('pure', 'bc', 'residual'), required=True)
    capture.add_argument('--output', type=Path, required=True)
    capture.add_argument('--parent', type=Path)
    capture.add_argument('--init', type=Path)
    spec, _ = capture.parse_known_args(remaining)
    if options.fit and options.candidate is not None:
        parser.error('Choose either a learned selector or an explicit candidate')
    mapping = resolve_mapping(spec.material, options.fit, options.map_mode, options.candidate or 0)
    if spec.method != 'residual' and mapping['candidate'] != 0:
        parser.error('Changing the video reference requires a residual arm')
    if spec.parent:
        parent_file = spec.parent.parent.parent/'s19_mapping.json'
        if (not parent_file.is_file()
                or json.loads(parent_file.read_text())['mapping'] != mapping['mapping']):
            parser.error('The frozen S19 parent must use the same video mapping')
        mapping['parent_sha256'] = digest(spec.parent)
    if spec.init:
        previous_run = spec.init.parent.parent
        previous_map = json.loads((previous_run/'s19_mapping.json').read_text())
        previous_cfg = json.loads((previous_run/'config.json').read_text())
        previous_summary = json.loads((previous_run/'summary.json').read_text())
        if (previous_map['mapping'] != mapping['mapping'] or previous_cfg['material'] != spec.material
                or previous_cfg['method'] != spec.method
                or previous_summary['status'] != 'completed'
                or previous_summary['budgets']['steps'] != previous_cfg['steps']
                or spec.init.parent.name != f"step_{previous_cfg['steps']:09d}"):
            raise ValueError('Use the same material, controller and mapping at the previous course endpoint')
        mapping['init_sha256'] = digest(spec.init)
    run_ppo, library = implementation()
    recipe = dict(mapping=mapping, command=remaining, library_sha256=library,
                  historical_driver_sha256=digest(Path(formal.__file__)))
    store = EpochStore(spec.output/'ppo_state.pkl', recipe)
    recipe_path = spec.output/'s19_resume.json'
    if options.resume and json.loads(recipe_path.read_text()) != recipe:
        raise ValueError('Resume does not match the archived S19 ball recipe')
    previous = store.load() if options.resume and store.path.exists() else None

    def load_records(output):
        path = output/'metrics.csv'
        if not options.resume or not path.exists():
            return []
        with path.open() as stream:
            rows = [{k: int(v) if k == 'step' else float(v) for k, v in r.items()}
                    for r in csv.DictReader(stream)]
        if rows and rows[-1]['step'] > (previous[1] if previous else 0):
            raise ValueError('Evaluation checkpoint is newer than the durable PPO state')
        return rows

    def train_with_checkpoint(**kwargs):
        return run_ppo(**kwargs, s19_restore=previous, s19_commit=store.save)

    def environment(config, workers):
        (spec.output/'s19_mapping.json').write_text(json.dumps(mapping, indent=2)+'\n')
        if not options.resume:
            recipe_path.write_text(json.dumps(recipe, indent=2)+'\n')
        return MappedBallEnv(dict(config, mapping=mapping['mapping']), workers)

    def evaluation_pool(workers):
        return PhysicsPool(dict(evaluation=True, mapping=mapping['mapping']), workers, WORKER)

    # Keep the archived S17 optimizer, checkpoints, budgets and scoring entry
    # point. Only the two scene factories are substituted in this process.
    job_runner, _ = instrument(formal.train_job, (
        ('    records = []\n', '    records = load_records(args.output)\n'),
        ('if args.incremental and args.course < 1.:', 'if args.course < 1.:'),
        ('parent=parent, incremental=True, course=args.course, traces=False)',
         'parent=parent, incremental=args.incremental, course=args.course, traces=False)'),
        ('        stage.mkdir(exist_ok=False)\n',
         '        if records and records[-1]["step"] == numeric_step:\n'
         '            return\n        stage.mkdir(exist_ok=True)\n'),
        ('        with (args.output/"metrics.csv").open("w") as stream:\n',
         '        temporary = args.output/"metrics.tmp"\n        with temporary.open("w") as stream:\n'),
        ('        print("EVAL", json.dumps(result), flush=True)\n',
         '        temporary.replace(args.output/"metrics.csv")\n'
         '        print("EVAL", json.dumps(result), flush=True)\n'),
    ), load_records=load_records, pool=evaluation_pool)
    entry, _ = instrument(formal.main, (
        ('    args.output.mkdir(parents=True, exist_ok=False)\n',
         '    args.output.mkdir(parents=True, exist_ok=resume)\n'),
    ), resume=options.resume, train_job=job_runner)
    with (patch.object(ball, 'OrcaBallEnv', environment), patch.object(formal, 'pool', evaluation_pool),
          patch.object(ball.train, 'train', train_with_checkpoint),
          patch.object(sys, 'argv', [sys.argv[0], *remaining])):
        entry()


if __name__ == '__main__':
    main()
