"""Collect frozen S06 labels while recording, and excluding, invalid numerical branches."""

from dataclasses import fields
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from flax import struct
import jax.numpy as jp
import numpy as np

import s19_cube_retarget as collector
from cylinder_s02_numerical_failure import FailurePhysics
from orca_s05_env import PadData
from orca_s06_env import CylinderPhysics, OrcaS06Grasp


@struct.dataclass
class LabelData(PadData):
    physics_invalid: object


class LabelPhysics(CylinderPhysics):
    batched = FailurePhysics.batched

    def __init__(self, *args, evidence_dir, **kwargs):
        self.evidence_dir = Path(evidence_dir)
        self.events = []
        self.batch_index = ()
        super().__init__(*args, **kwargs)

    def pack(self, data):
        base = super().pack(data)
        return LabelData(**{field.name: getattr(base, field.name) for field in fields(PadData)},
                         physics_invalid=np.asarray(False))

    def _single(self, mode, *arrays):
        if mode != 's06_label_step':
            return super()._single(mode, *arrays)
        words, ctrl, mocap, force, active = arrays
        if bool(active[0]):
            try:
                return super()._single('forced_step', words, ctrl, mocap, force)
            except FloatingPointError as error:
                warnings = self.scratch_data().warning.number.copy()
                before = self.restore(words)
                self.evidence_dir.mkdir(parents=True, exist_ok=True)
                filename = f'event_{len(self.events):04d}.npz'
                np.savez_compressed(self.evidence_dir/filename, integration_words=words,
                                    qpos=before.qpos, qvel=before.qvel, ctrl=ctrl, mocap=mocap, force=force)
                self.events.append(dict(batch_index=list(self.batch_index), incoming_time=float(before.time),
                                        warning_counts=warnings.tolist(), error=str(error), state_file=filename,
                                        input_sha256=sha256(np.asarray(words).tobytes()).hexdigest()))
        # Use the saved finite input only as a placeholder for the discarded branch.
        before = self.restore(words)
        result = super()._single('forward', words, before.qpos.copy(), before.qvel.copy(),
                                 before.ctrl.copy(), before.mocap_pos.copy())
        return result.replace(physics_invalid=np.asarray(True))


class GuardedCylinder(OrcaS06Grasp):
    def __init__(self, *args, evidence_dir, **kwargs):
        super().__init__(*args, **kwargs)
        self.native = LabelPhysics(self.mj_model, np.asarray(self.sensor_membership), self.contact_cone,
                                   self.n_substeps, self._forbidden_gids, True, evidence_dir=evidence_dir)

    def _step_physics(self, data, ctrl):
        return self.native.call('s06_label_step', data.integration_words, ctrl, data.mocap_pos,
                                data.external_force, jp.atleast_1d(~data.physics_invalid))

    def step(self, state, action):
        nxt = super().step(state, action)
        return nxt.replace(done=jp.where(nxt.data.physics_invalid, jp.float32(1), nxt.done))


def main():
    original = collector.fixed_env

    def fixed_env(task, model, arm, reference, benchmark, *, audit=False, numerical_evidence=None, **kwargs):
        if task == 'S06' and numerical_evidence is not None:
            return GuardedCylinder(model, arm, reference, benchmark=benchmark, evidence_dir=numerical_evidence)
        return original(task, model, arm, reference, benchmark, audit=audit, numerical_evidence=numerical_evidence,
                        **kwargs)

    with patch.object(collector, 'fixed_env', fixed_env), patch.object(
            collector, 'NUMERICAL_TASKS', collector.NUMERICAL_TASKS | {'S06'}):
        collector.main()


if __name__ == '__main__':
    main()
