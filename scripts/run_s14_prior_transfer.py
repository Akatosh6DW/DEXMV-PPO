"""Explicit cross-reference initialization for S14; never relabel old training.

The initializer manifest describes compatibility with the new environment,
not the training provenance of the linked weights. Both references and the
source training config are retained in transfer.json.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

import run_s14_critic as training
from run_s14_job import make_env
from s13_runtime import digest, write_json


def prepare(source_input, reference, checkpoint, destination):
    directory = checkpoint.parent
    if not (directory / "run_config.json").exists():
        directory = directory.parent
    original = json.loads((directory / "run_config.json").read_text())
    assert original["reference_sha256"] == digest(source_input / "reference.npz")
    assert original["model_sha256"] == digest(source_input / "model.xml")
    assert original["method"] == "residual"
    with np.load(reference, allow_pickle=False) as derived:
        assert str(derived["unsmoothed_reference_sha256"]) == original["reference_sha256"]
        with np.load(source_input / "reference.npz", allow_pickle=False) as source:
            for key in source.files:
                if key != "ctrl":
                    np.testing.assert_array_equal(derived[key], source[key])
            np.testing.assert_array_equal(derived["ctrl"][[0, -1]], source["ctrl"][[0, -1]])
    make_env("S07", source_input / "model.xml", "residual", reference,
             pad_shaping=2., height_weight=5.)
    destination.mkdir(parents=True, exist_ok=False)
    for name, path in (("model.xml", source_input / "model.xml"), ("reference.npz", reference)):
        (destination / name).symlink_to(path.resolve())
    initialization = destination / "initialization"
    initialization.mkdir()
    (initialization / "params.pkl").symlink_to(checkpoint.resolve())
    write_json(initialization / "run_config.json", dict(original,
        reference_sha256=digest(reference), reference=str(reference.resolve()),
        role="untrained cross-reference initializer; NOT a new trained checkpoint",
        transfer_manifest=str((destination / "transfer.json").resolve())))
    write_json(destination / "transfer.json", dict(source_checkpoint=str(checkpoint.resolve()),
        checkpoint_sha256=digest(checkpoint), source_training_config=original,
        new_reference=str(reference.resolve()), new_reference_sha256=digest(reference),
        source_reference_sha256=original["reference_sha256"],
        weights_changed=False, optimizer_restored=False,
        meaning="Transfer identical actor/critic weights to a smoothed prior; evaluate step zero anew"))
    return initialization / "params.pkl"


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--new-reference", required=True, type=Path)
    parser.add_argument("--transfer-input", required=True, type=Path)
    args, rest = parser.parse_known_args()
    def value(flag):
        return rest[rest.index(flag) + 1]
    checkpoint = prepare(Path(value("--input")), args.new_reference,
                         Path(value("--checkpoint")), args.transfer_input)
    rest[rest.index("--input") + 1] = str(args.transfer_input)
    rest[rest.index("--checkpoint") + 1] = str(checkpoint)
    sys.argv = [sys.argv[0], *rest]
    training.main()


if __name__ == "__main__":
    main()
