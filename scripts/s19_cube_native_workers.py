"""Partition independent audited cube physics calls without reshaping inference."""

from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path
import sys
import traceback

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'Aero-Hand/sim_rl/mujoco_playground'))
from orca_suite_env import AuditedData, AuditedPhysics
from s12_physics_worker import read_message, write_message

FIELDS = tuple(field.name for field in fields(AuditedData))


def main():
    mujoco.set_mju_user_warning(lambda message: print(message, file=sys.stderr, flush=True))
    config = read_message(sys.stdin.buffer)
    model = mujoco.MjModel.from_binary_path('partition.mjb', assets={'partition.mjb': config['model']})
    membership = np.frombuffer(config['membership'], dtype=config['membership_dtype']).reshape(config['membership_shape'])
    physics = AuditedPhysics(model, membership, config['cone'],
                             config['substeps'], config['forbidden'], config['audit'])
    write_message(sys.stdout.buffer, dict(ready=True, config=config))
    while True:
        try:
            mode, cases = read_message(sys.stdin.buffer)
        except EOFError:
            return
        try:
            result = [tuple(getattr(row, key) for key in FIELDS)
                      for row in (physics.single(mode, *arrays) for arrays in cases)]
            write_message(sys.stdout.buffer, dict(result=result))
        except Exception:
            write_message(sys.stdout.buffer, dict(error=traceback.format_exc()))


@contextmanager
def partition_cube(native, workers):
    if workers == 1:
        yield
        return
    if type(native) is not AuditedPhysics or workers not in (2, 3):
        raise ValueError('Use two or three workers with the original audited cube callback')

    from s12_physics_pool import PhysicsPool

    original = native.batched
    buffer = np.empty(mujoco.mj_sizeModel(native.model), np.uint8)
    mujoco.mj_saveModel(native.model, buffer=buffer)
    membership = np.ascontiguousarray(native.membership)
    initial = dict(model=buffer.tobytes(), membership=membership.tobytes(),
                   membership_dtype=membership.dtype.str, membership_shape=membership.shape,
                   cone=native.cone, substeps=native.substeps, forbidden=native.forbidden.tolist(),
                   audit=native.audit_enabled)
    # A dedicated process entry point keeps the JAX policy runtime in the parent.
    pool = PhysicsPool(initial, workers, Path(__file__).resolve())
    try:
        def batch(mode, *arrays):
            arrays = tuple(np.asarray(a) for a in arrays)
            shape = arrays[0].shape[:-1]
            count = int(np.prod(shape))
            if count < 2*workers:
                return original(mode, *arrays)
            flat = [a.reshape((count, *a.shape[len(shape):])) for a in arrays]
            answers = pool.map(mode, list(zip(*flat, strict=True)))
            data = {key: np.stack(items).reshape((*shape, *items[0].shape))
                    for key, items in zip(FIELDS, zip(*answers, strict=True), strict=True)}
            return AuditedData(**data)

        native.batched = batch
        yield
    finally:
        native.batched = original
        pool.close()


if __name__ == '__main__':
    main()
