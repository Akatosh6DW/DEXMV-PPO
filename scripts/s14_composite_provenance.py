"""Bind trusted local composite policies to a zero-mean frozen-base origin."""

import copy
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np

from s14_checkpoint_interface import critic_context_metadata, motion_metadata


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_same_tree(actual, expected):
    import jax
    if jax.tree_util.tree_structure(actual) != jax.tree_util.tree_structure(expected):
        raise ValueError("Initialization tree structure differs from frozen parent")
    for a, b in zip(jax.tree_util.tree_leaves(actual), jax.tree_util.tree_leaves(expected)):
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
            raise ValueError("Initialization differs from the registered zero-mean parent copy")
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite controller initialization")


def zero_mean_parent(parent):
    expected = copy.deepcopy(parent)
    head = expected[1]["params"]["hidden_2"]
    if head["bias"].shape != (34,) or head["kernel"].shape != (128, 34):
        raise ValueError("Expected registered 17-action parent head")
    for key in ("kernel", "bias"):
        value = np.array(head[key], copy=True)
        value[..., :17] = 0
        head[key] = value
    return expected


def validate_origin(directory, config, training, parent_checkpoint, parent_config):
    metadata = motion_metadata(directory, config)
    if metadata.get("gate_memory") != "episode_running_max":
        raise ValueError("Only the explicitly registered latched-motion architecture is allowed")
    parent_sha = sha(parent_checkpoint)
    if metadata["base_checkpoint_sha256"] != parent_sha:
        raise ValueError("Composite uses a different frozen parent")
    base_path = Path(metadata["base_checkpoint"])
    if sha(base_path) != parent_sha:
        raise ValueError("Frozen base file changed")
    base_config_path = base_path.parent/"run_config.json"
    if not base_config_path.is_file():
        base_config_path = base_path.parent.parent/"run_config.json"
    base_config = json.loads(base_config_path.read_text())
    for key in ("method", "actor_dim", "critic_dim", "model_sha256", "reference_sha256"):
        if base_config[key] != parent_config[key] or config[key] != parent_config[key]:
            raise ValueError("Composite origin interface mismatch: " + key)
    if base_config.get("motion_residual") or base_config.get("phase_guard"):
        raise ValueError("Nested composite bases are not registered")
    initial_path = Path(config["checkpoint"])
    initial_sha = sha(initial_path)
    if initial_sha != training["checkpoint_sha256"] or initial_sha != config["checkpoint_sha256"]:
        raise ValueError("New-branch initialization hash mismatch")
    # These are local artifacts produced by this project, not downloaded pickles.
    parent = pickle.loads(parent_checkpoint.read_bytes())
    expected = zero_mean_parent(parent)
    initial = pickle.loads(initial_path.read_bytes())
    critic_context_metadata(config, initial)
    assert_same_tree(initial, expected)
    step0 = directory/"step_000000000/params.pkl"
    assert_same_tree(pickle.loads(step0.read_bytes()), expected)
    for name, digest in config["source_sha256"].items():
        if Path(name).name != name or sha(directory/"sources"/name) != digest:
            raise ValueError("Training source snapshot mismatch: " + name)
    return dict(kind="latched_motion_v1", metadata=metadata,
        initializer=str(initial_path.absolute()), initializer_sha256=initial_sha,
        zero_correction_checkpoint=str(step0.absolute()), zero_correction_checkpoint_sha256=sha(step0),
        base_config=str(base_config_path.absolute()), base_config_sha256=sha(base_config_path))
