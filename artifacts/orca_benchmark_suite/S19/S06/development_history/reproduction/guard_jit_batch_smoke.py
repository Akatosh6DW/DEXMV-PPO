import os
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from collect_s19_s06_guarded_labels import LabelPhysics
from orca_s05_env import PadData
from orca_s06_env import CylinderPhysics

model_path = Path('artifacts/orca_benchmark_suite/S06/P03_refine/model.xml')
model = mujoco.MjModel.from_xml_path(str(model_path))
names = [model.geom(i).name for i in range(model.ngeom)]
membership = np.asarray([[name.startswith(f'orca_{part}_') for name in names]
    for part in ('thumb', 'index', 'middle', 'ring', 'pinky')])
forbidden = [i for i, name in enumerate(names) if 'palm' in name or 'support' in name]
cone = 'elliptic' if model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC else 'pyramidal'
parameters = (model, membership, cone, round(.05/model.opt.timestep), forbidden, True)
plain = CylinderPhysics(*parameters)
with TemporaryDirectory(prefix='dexmv-s06-guard-jit-') as scratch:
    guarded = LabelPhysics(*parameters, evidence_dir=scratch)
    initial = mujoco.MjData(model)
    mujoco.mj_forward(model, initial)
    packed = plain.pack(initial)
    initial_trajectory = guarded.pack(initial)
    words, ctrl, mocap = packed.integration_words, packed.ctrl, packed.mocap_pos

    def one(forces):
        def tick(state, force):
            nxt = guarded.call('s06_label_step', state.integration_words, ctrl, mocap, force,
                               jp.atleast_1d(~state.physics_invalid))
            return nxt, nxt.physics_invalid
        return jax.lax.scan(tick, initial_trajectory, forces)

    def vmap_one(forces):
        return jax.vmap(one)(forces)

    force_table = np.zeros((2, 2, 2, 3), dtype=np.float32)
    force_table[1, 0, :, 0] = 1e36
    branches, history = jax.device_get(jax.jit(jax.vmap(vmap_one))(force_table))
    expected_invalid = np.asarray([[False, False], [True, False]])
    np.testing.assert_array_equal(branches.physics_invalid, expected_invalid)
    np.testing.assert_array_equal(history, np.broadcast_to(expected_invalid[..., None], (2, 2, 2)))
    expected = plain.single('forced_step', words, ctrl, mocap, force_table[0, 0, 0])
    expected = plain.single('forced_step', expected.integration_words, ctrl, mocap, force_table[0, 0, 1])
    for index in [(0, 0), (0, 1), (1, 1)]:
        for field in fields(PadData):
            np.testing.assert_array_equal(getattr(branches, field.name)[index], getattr(expected, field.name))
    event, = guarded.events
    assert event['batch_index'] == [1, 0] and event['incoming_time'] == 0.0
    assert event['input_sha256'] == sha256(words.tobytes()).hexdigest()
    assert guarded.restore(branches.integration_words[1, 0]).time == 0.0
    print(json.dumps(dict(physical_model_sha256=sha256(model_path.read_bytes()).hexdigest(),
        registered_collector_sha256=sha256(Path('scripts/s19_cube_retarget.py').read_bytes()).hexdigest(),
        guard_source_sha256=sha256(Path('scripts/collect_s19_s06_guarded_labels.py').read_bytes()).hexdigest(),
        shape='2 reset slots x 2 correction branches x 2 solver callbacks', healthy_branches_equal=3,
        source_fields_equal=len(fields(PadData)), synthetic_warning_record_once=True,
        failure_batch_index=event['batch_index'], jax_version=jax.__version__),indent=2))
