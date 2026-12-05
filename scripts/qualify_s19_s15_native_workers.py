"""Compare native S15 worker counts at the same frozen checkpoint on the frozen held-out episodes."""
from argparse import ArgumentParser
import fcntl
import json
from pathlib import Path

import jax
import numpy as np

from evaluate_s19_s15 import (
    FIT, OUTPUT, bind_run, comparison_path, completed, digest, evaluate, locked_history, selected_jobs,
)


def read(path):
    return json.loads(path.read_bytes())


def qualify(out, task):
    if (jax.default_backend() != 'cpu' or jax.config.jax_default_matmul_precision != 'highest'
            or jax.config.jax_pmap_shmap_merge):
        raise ValueError('Use the registered CPU evaluator environment')
    out.mkdir(parents=True, exist_ok=True)
    with (out/'qualification.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        step = 163840
        tag = f'step_{step:09d}'
        name = 'base_residual_s16011'
        root = OUTPUT/'repeats/r1/recovery'
        single = root/'heldout/base'/(tag if task == 'curves' else 'transfer')
        other = out/('two_workers' if task == 'curves' else 'two_workers_transfer')
        if single.resolve() == other.resolve():
            raise ValueError('The qualification needs its own directory')
        archive, history_lock = locked_history()
        job = selected_jobs(archive, 1, 'recovery')[name]
        frozen_path = comparison_path()
        study = read(frozen_path)
        binding = bind_run(root/'base', job, 'recovery', FIT)
        if (study['archived_evaluation_lock_sha256'] != history_lock
                or study['comparisons']['r1/recovery'][name] != binding):
            raise ValueError('S15 reference bindings changed')
        manifest = dict(binding, lock_sha256=digest(frozen_path))
        if not completed(single, manifest, step, task, study['seeds']):
            raise ValueError('Missing full one-worker comparison')
        evaluate(root/'base', name, job, manifest, other, step, task, study['seeds'], 2)
        if read(single/'summary.json') != read(other/'summary.json'):
            raise ValueError('S15 outcome metrics differ across worker counts')
        configurations = [read(p/'config.json') for p in (single, other)]
        if [cfg.pop('native_workers') for cfg in configurations] != [1, 2] or configurations[0] != configurations[1]:
            raise ValueError('S15 checkpoint or evaluation conditions differ')
        checks = {}
        conditions = {'nominal': Path(tag)/'nominal', 'push960': Path(tag)/'push960'} if task == 'curves' else {'triple6': Path('.')}
        for condition, relative in conditions.items():
            a, b = (p/relative for p in (single, other))
            if digest(a/'episodes.json') != digest(b/'episodes.json'):
                raise ValueError(f'Per-episode results differ for {condition}')
            with np.load(a/'initial_states.npz', allow_pickle=False) as left, np.load(b/'initial_states.npz', allow_pickle=False) as right:
                if set(left.files) != set(right.files):
                    raise ValueError('Reset schema differs')
                for key in left.files:
                    np.testing.assert_array_equal(left[key], right[key])
            traces = [read(p/'trajectories.receipt.json') for p in (a, b)]
            if traces[0]['fields'] != traces[1]['fields'] or traces[0]['episodes'] != len(study['seeds']):
                raise ValueError(f'Full-trajectory field hashes differ for {condition}')
            checks[condition] = dict(cases=len(study['seeds']), fields=len(traces[0]['fields']),
                                     episodes_sha256=digest(a/'episodes.json'),
                                     one_worker_receipt_sha256=digest(a/'trajectories.receipt.json'),
                                     two_worker_receipt_sha256=digest(b/'trajectories.receipt.json'))
        seconds = [(p/'summary.json').stat().st_mtime - (p/'config.json').stat().st_mtime for p in (single, other)]
        proof = dict(step=step, registered_checkpoint_sha256=manifest['checkpoint_sha256'][str(step)],
                     conditions=checks, evaluator_config_to_summary_seconds=dict(zip(('one', 'two'), seconds)),
                     elapsed_ratio_two_over_one=seconds[1]/seconds[0])
        receipt = out/('qualification.json' if task == 'curves' else 'transfer_qualification.json')
        temp = receipt.with_suffix('.tmp')
        temp.write_text(json.dumps(proof, indent=2)+'\n')
        temp.replace(receipt)
        print(json.dumps(proof), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', choices=('curves', 'transfer'), default='curves')
    args = parser.parse_args()
    qualify(args.output, args.task)
