"""Measure native S16 replay partitioning on matched physical traces."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import pickle
from time import perf_counter

import jax
import numpy as np

from evaluate_s19_s16_curriculum import SERIES, STUDY, digest, make_env, native_run, read, rows_for, save
from replay_s19_s16_holdout import checkpoint_network
from s15_controllers import evaluator
from orca_s06_env import CylinderPhysics
from s19_ppo_resume import instrument


@contextmanager
def threaded_native(native):
    if type(native) is not CylinderPhysics:
        raise TypeError('This throughput probe expects the original S16 cylinder physics')
    copies = [CylinderPhysics(native.model,native.membership,native.cone,native.substeps,
                              native.forbidden,native.audit_enabled) for _ in range(2)]
    serial = native.batched
    with ThreadPoolExecutor(max_workers=2) as pool:
        def batched(mode,*arrays):
            leading = arrays[0].shape[:-1]
            count = int(np.prod(leading))
            if count < 4:
                return serial(mode,*arrays)
            chunks = [np.array_split(np.asarray(array).reshape((count,*array.shape[len(leading):])),2)
                      for array in arrays]
            futures = [pool.submit(worker.batched,mode,*part) for worker,part in zip(copies,zip(*chunks),strict=True)]
            return jax.tree_util.tree_map(
                lambda *parts: np.concatenate(parts).reshape((*leading,*parts[0].shape[1:])),
                *(future.result() for future in futures))

        native.batched = batched
        try:
            yield
        finally:
            native.batched = serial


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if jax.default_backend() != 'cpu' or jax.config.jax_default_matmul_precision != 'highest':
        raise ValueError('Use the registered CPU replay environment')
    seeds = read(STUDY/'S15/F01_registered/protocol.json')['heldout_seeds'][:4]
    run, cfg, model, reference = native_run('recovery', 1, rows_for(SERIES['curriculum']), seeds)
    weight = run/'step_000000000/params.pkl'
    params = pickle.loads(weight.read_bytes())
    condition, horizon = 'push960', 240
    env = make_env('S07',model,'residual',reference,condition=condition,
                   pad_shaping=cfg['pad_shaping'],height_weight=cfg['height_weight'])
    net, _ = checkpoint_network(env, 0, .1)
    short, _ = instrument(evaluator,(('length=800','length=profile_steps'),),profile_steps=horizon)
    evaluate = short(env, net, seeds)
    start = perf_counter()
    compiled = evaluate.lower(params).compile()
    compile_seconds = perf_counter()-start
    records = {}
    start = perf_counter()
    reference_trace = jax.device_get(compiled(params))
    records[1] = perf_counter()-start
    print('serial seconds', records[1], flush=True)
    with threaded_native(env.native):
        start = perf_counter()
        resets, traces = jax.device_get(compiled(params))
        records[2] = perf_counter()-start
    np.testing.assert_array_equal(resets,reference_trace[0])
    for key, trace in traces.items():
        np.testing.assert_array_equal(trace,reference_trace[1][key],err_msg=key)
    start_force = np.linalg.norm(traces['applied_force'][:,200:204],axis=-1)
    np.testing.assert_allclose(start_force,9.6,rtol=1e-6)
    print('threaded seconds', records[2], flush=True)
    save(args.output,dict(seeds=seeds, horizon=horizon, condition=condition, compile_seconds=compile_seconds,
         checkpoint_sha256=digest(weight), reference_sha256=digest(reference), identical_full_traces=True,
         worker_type='native callbacks in one process', seconds_by_threads=records, speedup=records[1]/records[2]))


if __name__ == '__main__':
    main()
