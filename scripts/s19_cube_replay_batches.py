"""Checkpoint independent cube rollouts while retaining whole-panel scoring."""

import time

import numpy as np


def replay_batches(directory, seeds, batch_size, evaluate):
    directory.mkdir(parents=True, exist_ok=True)
    initial, trace, elapsed = None, None, 0.
    for start in range(0, len(seeds), batch_size):
        batch = seeds[start:start+batch_size]
        path = directory/f'{start:06d}.npz'
        if path.is_file():
            with np.load(path, allow_pickle=False) as saved:
                if saved['seeds'].tolist() != batch:
                    raise ValueError(f'Cube replay seeds changed at {path}')
                reset = saved['initial_qpos']
                data = {name: saved[name] for name in saved.files if name not in ('seeds', 'initial_qpos', 'elapsed')}
                elapsed += float(saved['elapsed'])
        else:
            before = time.monotonic()
            reset, data = evaluate(np.asarray(batch, dtype=np.int32))
            seconds = time.monotonic()-before
            elapsed += seconds
            temporary = path.with_suffix('.tmp.npz')
            np.savez(temporary, seeds=batch, initial_qpos=reset, elapsed=seconds, **data)
            temporary.replace(path)
            print(f'Cube replay {directory.name}: {start+len(batch)}/{len(seeds)} cases saved', flush=True)
        arrays = {'initial_qpos': reset, **data}
        if trace is None:
            trace = {name: np.empty((len(seeds), *array.shape[1:]), dtype=array.dtype)
                     for name, array in arrays.items()}
            initial = trace['initial_qpos']
        if arrays.keys() != trace.keys():
            raise ValueError(f'Cube trace fields changed at {path}')
        for name, array in arrays.items():
            target = trace[name][start:start+len(batch)]
            if array.shape != target.shape or array.dtype != target.dtype:
                raise ValueError(f'Cube trace batch has a different shape or dtype at {path}: {name}')
            target[:] = array
    del trace['initial_qpos']
    return initial, trace, elapsed


def clear_batches(directory, seeds, batch_size):
    for start in range(0, len(seeds), batch_size):
        path = directory/f'{start:06d}.npz'
        path.unlink(missing_ok=True)
        path.with_suffix('.tmp.npz').unlink(missing_ok=True)
    directory.rmdir()
