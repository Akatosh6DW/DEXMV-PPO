"""Run resumable archived pose PPO with its original or retargeted reference."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from s19_ppo_resume import EpochStore, implementation, instrument


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = ArgumentParser(add_help=False)
    parser.add_argument('--task', choices=('S09', 'S10', 'S12'), required=True)
    reference = parser.add_mutually_exclusive_group(required=True)
    reference.add_argument('--fit', type=Path)
    reference.add_argument('--archived-control', action='store_true')
    parser.add_argument('--map-mode', choices=('original', 'fixed', 'nominal', 'recovery'), default='recovery')
    parser.add_argument('--resume', action='store_true')
    options, remaining = parser.parse_known_args()
    run = __import__(f'run_{options.task.lower()}_job')
    classname = f'Orca{options.task}Grasp'
    env_class = getattr(run, classname)
    if '--help' in remaining or '-h' in remaining:
        with patch.object(sys, 'argv', [sys.argv[0], *remaining]):
            run.main()
        return
    capture = ArgumentParser(add_help=False)
    capture.add_argument('--output', type=Path, required=True)
    capture.add_argument('--method', required=True)
    capture.add_argument('--input', type=Path)
    capture.add_argument('--selection', type=Path)
    capture.add_argument('--checkpoint', type=Path)
    capture.add_argument('--dataset', type=Path)
    spec, _ = capture.parse_known_args(remaining)
    if options.fit and spec.method != 'residual':
        parser.error('A retargeted reference requires a residual policy')
    if options.archived_control and (options.task == 'S12' or spec.method not in ('ppo', 'guided', 'residual')):
        parser.error('Archived PPO controls are available for S09 and S10')
    controls = None
    if options.task == 'S09':
        model, source = spec.input/'model.xml', spec.input/'reference.npz'
    elif options.task == 'S10':
        model = run.OUT/'inputs/model.xml'
        source = spec.selection or run.OUT/'inputs/selection_v2.json'
    else:
        from s19_pose_retarget import ROOT

        model, source = ROOT/'S12/study_v2/model.xml', run.REFERENCE
    ppo, library = implementation()
    recipe = dict(task=options.task, command=remaining, library_sha256=library,
                  driver_sha256=digest(Path(run.__file__)))
    if options.fit:
        fit = json.loads(options.fit.read_text())
        if fit['task'] != options.task or fit['model_sha256'] != digest(model) or fit['source_sha256'] != digest(source):
            raise ValueError('The mapping was fitted for a different historical scene or source')
        reference_path = options.fit.with_name(f'{options.map_mode}_reference.npz')
        reference_hash = digest(reference_path)
        if reference_hash != fit['methods'][options.map_mode]['sha256']:
            raise ValueError('Frozen mapped bank was modified')
        if spec.checkpoint:
            before = spec.checkpoint.parent.parent/'s19_mapping.json'
            if not before.is_file() or json.loads(before.read_text())['mapped_reference_sha256'] != reference_hash:
                raise ValueError('Checkpoint was trained with a different retargeted bank')
        with np.load(reference_path, allow_pickle=False) as archive:
            controls = archive['ctrl'] if options.task == 'S09' else archive['ctrl'][0]
        recipe.update(fit_sha256=digest(options.fit), mode=options.map_mode, mapped_reference_sha256=reference_hash)
    else:
        recipe.update(mode='archived_control', model_sha256=digest(model), source_sha256=digest(source))
        if spec.dataset:
            recipe['dataset_sha256'] = digest(spec.dataset)
        if spec.checkpoint and (spec.checkpoint.parent.parent/'s19_mapping.json').is_file():
            raise ValueError('An original control cannot start from retargeted weights')
    store = EpochStore(spec.output/'ppo_state.pkl', recipe)
    metadata = spec.output/'s19_resume.json'
    if options.resume and json.loads(metadata.read_text()) != recipe:
        raise ValueError('PPO resume state must match the exact archived recipe')
    previous = store.load() if options.resume and store.path.exists() else None

    def load_records(output):
        path = output/'metrics.csv'
        if not options.resume or not path.exists():
            return []
        with path.open() as stream:
            rows = [{k: int(v) if k == 'step' else float(v) if v else None for k, v in r.items()}
                    for r in csv.DictReader(stream)]
        if rows and rows[-1]['step'] > (previous[1] if previous else 0):
            raise ValueError('Saved scores are newer than the optimization state')
        return rows

    def train_with_checkpoint(**kwargs):
        return ppo(**kwargs, s19_restore=previous, s19_commit=store.save)

    def environment(*args, **kwargs):
        result = env_class(*args, **kwargs)
        if controls is not None:
            if (result.reference_ctrl.shape != controls.shape or not np.isfinite(controls).all()
                    or np.any(controls < np.asarray(result._lowers)-1e-6)
                    or np.any(controls > np.asarray(result._uppers)+1e-6)):
                raise ValueError('Mapped reference is incompatible with the archived hand')
            result.reference_ctrl = run.jp.asarray(controls)
            (spec.output/'s19_mapping.json').write_text(json.dumps(dict(task=options.task,
                fit=str(options.fit.resolve()), fit_sha256=recipe['fit_sha256'], mode=options.map_mode,
                mapped_reference_sha256=recipe['mapped_reference_sha256']), indent=2)+'\n')
        if not options.resume:
            metadata.write_text(json.dumps(recipe, indent=2)+'\n')
        return result

    # Preserve the archived PPO update and contact-score implementation.
    row_marker = '    rows = []; started' if options.task == 'S10' else '    rows = []\n'
    row_init = ('    rows = load_records(a.output); started' if options.task == 'S10'
                else '    rows = load_records(a.output)\n')
    printed = {'S09': '        print(json.dumps(row),flush=True)\n',
               'S10': '        print(json.dumps(row), flush=True)\n',
               'S12': '        print("EVAL", json.dumps(row), flush=True)\n'}[options.task]
    entry, _ = instrument(run.main, (
        ('a.output.mkdir(parents=True, exist_ok=False)', 'a.output.mkdir(parents=True, exist_ok=resume)'),
        (row_marker, row_init),
        ('    def callback(step, _policy, current):\n',
         '    def callback(step, _policy, current):\n'
         '        if rows and rows[-1]["step"] == int(step):\n            return\n'),
        ('folder.mkdir(exist_ok=False)', 'folder.mkdir(exist_ok=True)'),
        ('sources.mkdir()', 'sources.mkdir(exist_ok=resume)'),
        ('        with (a.output/"metrics.csv").open("w") as f:\n',
         '        temporary = a.output/"metrics.tmp"\n        with temporary.open("w") as f:\n'),
        (printed, '        temporary.replace(a.output/"metrics.csv")\n'+printed),
    ), resume=options.resume, load_records=load_records, **{classname: environment})
    with (patch.object(run.train, 'train', train_with_checkpoint),
          patch.object(sys, 'argv', [sys.argv[0], *remaining])):
        entry()


if __name__ == '__main__':
    main()
