"""Version a contact-model correction and explicit untrained weight transfer.

Original files are immutable. The weights were trained in the old model; the
new run_config is compatibility metadata, not a claim of new-model training.
"""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from s13_runtime import digest, write_json


def prepare(source, checkpoint, output, timestep=.001):
    if timestep not in (.001, .0005):
        raise ValueError("Use an audited candidate timestep")
    directory = checkpoint.parent
    if not (directory/"run_config.json").exists():
        directory = directory.parent
    old = json.loads((directory/"run_config.json").read_text())
    for field, value in dict(model_sha256=digest(source/"model.xml"),
            reference_sha256=digest(source/"reference.npz"), method="residual",
            actor_dim=123, critic_dim=140).items():
        if old[field] != value:
            raise ValueError("Source mismatch: " + field)
    if (directory/"phase_guard_config.json").exists():
        raise ValueError("Cannot transfer only half of a composite controller")
    original_model = mujoco.MjModel.from_xml_path(str(source/"model.xml"))
    if original_model.opt.timestep != .005 or original_model.opt.noslip_iterations != 0:
        raise ValueError("Expected unmodified historical S07 physics")
    np.testing.assert_allclose(original_model.geom_solref,
                               np.broadcast_to([.008, 1.], original_model.geom_solref.shape))
    tree = ET.parse(source/"model.xml")
    tree.getroot().find("option").set("timestep", str(timestep))
    tree.getroot().find("option").set("noslip_iterations", "3")
    for geom in tree.iter("geom"):
        if "solref" in geom.attrib:
            geom.set("solref", "0.010 1")
    output.mkdir(parents=True, exist_ok=False)
    tree.write(output/"model.xml", encoding="utf-8")
    (output/"reference.npz").symlink_to((source/"reference.npz").resolve())
    model = mujoco.MjModel.from_xml_path(str(output/"model.xml"))
    np.testing.assert_allclose(model.geom_solref[:,0], .01)
    for field in ("geom_friction", "geom_size", "geom_pos", "geom_quat", "body_mass", "body_inertia",
                  "actuator_ctrlrange", "actuator_gainprm", "actuator_biasprm"):
        np.testing.assert_array_equal(getattr(original_model, field), getattr(model, field))
    initialization = output/"initialization"
    initialization.mkdir()
    (initialization/"params.pkl").symlink_to(checkpoint.resolve())
    write_json(initialization/"run_config.json", dict(old,
        model=str((output/"model.xml").resolve()), model_sha256=digest(output/"model.xml"),
        reference=str((output/"reference.npz").resolve()),
        role="untrained cross-model initializer; source policy trained under historical contact model",
        transfer_manifest=str((output/"transfer.json").resolve())))
    write_json(output/"transfer.json", dict(source_checkpoint=str(checkpoint.resolve()),
        checkpoint_sha256=digest(checkpoint), source_training_config=old,
        source_model_sha256=digest(source/"model.xml"), new_model_sha256=digest(output/"model.xml"),
        source_reference_sha256=digest(source/"reference.npz"), weights_changed=False,
        reference_changed=False, optimizer_restored=False, timestep=timestep, control_dt=.05,
        noslip_iterations=3, effective_contact_time_constant=.01,
        source_sha256=digest(Path(__file__)),
        scope="New contact model; must compare frozen baseline and learned policy within this model"))
    return initialization/"params.pkl"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timestep", type=float, default=.001)
    args = parser.parse_args()
    print(prepare(args.input, args.checkpoint, args.output, args.timestep))


if __name__ == "__main__":
    main()
