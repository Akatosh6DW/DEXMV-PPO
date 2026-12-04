"""Distribute independent native MuJoCo callback cases without reshaping JAX inference."""

from contextlib import contextmanager
import multiprocessing

import jax
import mujoco
import numpy as np

from s13_runtime import model_bytes
from orca_s06_env import CylinderPhysics
from s15_disturbances import ScheduledPhysics


_worker_physics = None


def _initialize_worker(binary, membership, cone, substeps, forbidden, audit, schedule):
    global _worker_physics
    model = mujoco.MjModel.from_binary_path("partition.mjb", assets={"partition.mjb": binary})
    args = (model, membership, cone, substeps, forbidden, audit)
    _worker_physics = CylinderPhysics(*args) if schedule is None else ScheduledPhysics(*args, **schedule)


def _batch(task):
    mode, arrays = task
    return _worker_physics.batched(mode, *arrays)


@contextmanager
def partition_native(native, workers):
    if workers <= 1:
        yield
        return
    if type(native) not in (CylinderPhysics, ScheduledPhysics):
        raise TypeError("Partitioning is audited for the registered cylinder callbacks")
    schedule = (dict(pulses=native.pulses, control_dt=native.control_dt)
                if type(native) is ScheduledPhysics else None)
    init = (model_bytes(native.model), native.membership, native.cone, native.substeps,
            native.forbidden, native.audit_enabled, schedule)
    original = native.batched
    # Forking a live JAX process is unsafe. The children initialize only physics.
    with multiprocessing.get_context("spawn").Pool(workers, _initialize_worker, init) as pool:
        def batched(mode, *arrays):
            arrays = tuple(np.asarray(a) for a in arrays)
            leading = arrays[0].shape[:-1]
            count = int(np.prod(leading))
            if count < workers * 2:
                return original(mode, *arrays)
            chunks = [np.array_split(a.reshape((count, *a.shape[len(leading):])), workers)
                      for a in arrays]
            results = pool.map(_batch, [(mode, part) for part in zip(*chunks)])
            return jax.tree_util.tree_map(
                lambda *parts: np.concatenate(parts).reshape((*leading, *parts[0].shape[1:])), *results)

        native.batched = batched
        try:
            yield
        finally:
            native.batched = original


def parallel_evaluator(factory, env, net, seeds, workers):
    compiled = factory(env, net, seeds)

    def evaluate(params):
        with partition_native(env.native, workers):
            return jax.block_until_ready(compiled(params))

    return evaluate
