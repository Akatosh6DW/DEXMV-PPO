"""Run S12's original PPO and evaluator with a hash-bound S19 reference."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import run_s12_job as training
import evaluate_s12_checkpoint as scoring
import jax
import jax.numpy as jp
import numpy as np

from s19_ppo_resume import EpochStore, implementation, instrument


ORIGINAL = training.REFERENCE


def reference_factory(mapping, candidate):
    def create(*args, **kwargs):
        env = training.OrcaS12Grasp(*args, **kwargs)
        if mapping is None:
            return env
        with np.load(mapping, allow_pickle=False) as archive:
            reference = archive['ctrl'][candidate, 0] if candidate is not None else archive['ctrl'][0]
        ranges = env.mj_model.actuator_ctrlrange
        if (reference.shape != env.reference_ctrl.shape or not np.isfinite(reference).all()
                or (reference < ranges[:, 0]-1e-7).any() or (reference > ranges[:, 1]+1e-7).any()):
            raise ValueError('Mapped S12 controls violate the original timing or joint limits')
        env.reference_ctrl = jp.asarray(reference, dtype=env.reference_ctrl.dtype)
        return env
    return create


def read_rows(path, maximum_step):
    if not path.is_file():
        return []
    with path.open() as stream:
        rows = [{key: int(value) if key == 'step' else float(value) for key, value in row.items()}
                for row in csv.DictReader(stream)]
    steps = [row['step'] for row in rows]
    if steps != sorted(set(steps)) or (steps and steps[-1] > maximum_step):
        raise ValueError('S12 scores are inconsistent with the resumable PPO state')
    return rows


def train(args, legacy, reference, factory):
    output = Path(legacy[legacy.index('--output')+1])
    if jax.default_backend() != 'cpu':
        raise RuntimeError('Use the CPU reproduction interpreter')
    optimizer, library_hash = implementation()
    runner_path = Path(training.__file__)
    contract = dict(args=legacy, reference_sha256=training.digest(reference), trainer_sha256=training.digest(runner_path),
                    wrapper_sha256=training.digest(Path(__file__)), optimizer_sha256=library_hash)
    if args.save_all_previews:
        contract['save_all_previews'] = True
    store = EpochStore(output/'ppo_state.pkl', contract)
    saved = store.load() if args.resume else None
    existing = read_rows(output/'metrics.csv', saved[1]) if saved else []
    if saved and saved[1] and not existing:
        raise ValueError('S12 resume requires the checkpoint score prefix')

    def checkpointed(**kwargs):
        return optimizer(**kwargs, s19_restore=saved, s19_commit=store.save)

    entry, _ = instrument(training.main, (
        ('a.output.mkdir(parents=True, exist_ok=False)', 'a.output.mkdir(parents=True, exist_ok=resume)'),
        ('sources.mkdir()', 'sources.mkdir(exist_ok=resume)'),
        ('    rows = []\n', '    rows = list(previous_rows)\n'),
        ('    def callback(step, _policy, current):\n',
         '    def callback(step, _policy, current):\n'
         '        if rows and int(step) <= rows[-1]["step"]:\n'
         '            return\n'),
        ('folder.mkdir(exist_ok=False)', 'folder.mkdir(exist_ok=True)'),
        ('        for i, trace in enumerate(traces):\n',
         '        for i, trace in enumerate(traces if save_all_previews else traces[:1]):\n'),
        ('        with (a.output/"metrics.csv").open("w") as f:\n',
         '        temporary = a.output/"metrics.tmp"\n        with temporary.open("w") as f:\n'),
        ('        print("EVAL", json.dumps(row), flush=True)\n',
         '        temporary.replace(a.output/"metrics.csv")\n        print("EVAL", json.dumps(row), flush=True)\n'),
    ), OrcaS12Grasp=factory, REFERENCE=reference, resume=args.resume, previous_rows=existing,
        save_all_previews=args.save_all_previews)
    with patch.object(training.train, 'train', checkpointed), patch.object(sys, 'argv', [sys.argv[0], *legacy]):
        entry()


def evaluate(legacy, reference, factory):
    entry, _ = instrument(scoring.main, (
        ('        for e,trace in zip(episodes,traces):\n'
         '            np.savez_compressed(a.output/f"trajectory_{e[\'seed\']}.npz", **trace)\n',
         '        for i, (e, trace) in enumerate(zip(episodes, traces, strict=True)):\n'
         '            e["initial_offset_m"] = trace["offset"][0].tolist()\n'
         '            if i == 0:\n'
         '                np.savez_compressed(a.output/f"trajectory_{e[\'seed\']}.npz", **trace)\n'),
    ), OrcaS12Grasp=factory, REFERENCE=reference)
    with patch.object(sys, 'argv', [sys.argv[0], *legacy]):
        entry()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--entry', choices=('train', 'evaluate'), required=True)
    parser.add_argument('--mapped-reference', type=Path)
    parser.add_argument('--probe-candidate', type=int, help='Index into a development candidate bank')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--save-all-previews', action='store_true')
    args, legacy = parser.parse_known_args()
    if args.probe_candidate is not None and (args.entry != 'train' or args.mapped_reference is None
                                             or '--steps' in legacy):
        parser.error('Candidate-bank checks only allow zero-step reference probes')
    if args.entry == 'evaluate' and (args.resume or args.probe_candidate is not None or args.save_all_previews):
        parser.error('Use a fresh independent evaluation block with a fitted reference')
    reference = args.mapped_reference or ORIGINAL
    factory = reference_factory(args.mapped_reference, args.probe_candidate)
    if args.entry == 'train':
        train(args, legacy, reference, factory)
    else:
        evaluate(legacy, reference, factory)


if __name__ == '__main__':
    main()
