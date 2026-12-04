"""Validate training-only critic extensions before actor-only S14 evaluation."""

import hashlib
import json

CONTEXT_FIELDS = ["friction_scale_minus_one", "mass_scale_minus_one", "push_force_div_9_6"]


def motion_metadata(directory, config):
    path = directory/"motion_residual_config.json"
    metadata = json.loads(path.read_text())
    if config.get("motion_residual") != metadata:
        raise ValueError("Motion controller metadata is missing or inconsistent")
    expected = dict(
        architecture="frozen video-residual actor plus motion-gated PPO correction",
        action="q_ref + .08*clip(base_actor(obs)+gate(obs)*new_actor(obs), -1, 1)",
        gate="zero before 3s; clip((object_speed_m_s-.02)/.08,0,1) afterwards",
        gate_velocity_actor_indices=[71, 72, 73], velocity_observation_scale=2.,
        future_event_label_used=False, condition_label_used=False, base_network_frozen=True,
        total_residual_bound_rad=.08, correction_limit_rad=.08,
        training_and_evaluation_same_composition=True)
    source_name = "run_s14_motion_residual.py"
    if metadata.get("gate_memory") == "episode_running_max":
        expected.update(
            architecture="frozen video-residual actor plus latched motion-gated PPO correction",
            action="q_ref + .08*clip(base_actor(obs)+latch*new_actor(obs), -1, 1)",
            gate="latch=max(previous_latch, motion_gate(obs)); reset latch=0 each physical episode",
            gate_memory="episode_running_max", gate_in_actor_observation=False)
        source_name = "run_s14_latched_motion.py"
        dependency = directory/"sources/run_s14_motion_residual.py"
        if hashlib.sha256(dependency.read_bytes()).hexdigest() != metadata["instantaneous_source_sha256"]:
            raise ValueError("Frozen instantaneous gate dependency hash mismatch")
    elif "gate_memory" in metadata:
        raise ValueError("Unregistered motion gate memory")
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError("Unregistered motion-controller setting: " + key)
    snapshot = directory/"sources"/source_name
    if hashlib.sha256(snapshot.read_bytes()).hexdigest() != metadata["source_sha256"]:
        raise ValueError("Frozen motion-controller source hash mismatch")
    return metadata


def critic_context_metadata(config, params):
    dimension = config.get("critic_dim")
    if dimension not in (140, 143) or config.get("actor_dim") != 123:
        raise ValueError("Unsupported actor/critic input dimensions")
    context = config.get("critic_context")
    if dimension == 143:
        if not isinstance(context, dict) or context.get("context") != CONTEXT_FIELDS:
            raise ValueError("Extended critic needs the exact registered context schema")
        for key, expected in (("actor_dim", 123), ("critic_dim", 143),
                              ("actor_privileged_input", False),
                              ("deployment_requires_context", False),
                              ("observation_normalization", False)):
            if key not in context or type(context[key]) is not type(expected) or context[key] != expected:
                raise ValueError("Invalid critic-only interface: " + key)
    elif context is not None:
        raise ValueError("Context metadata conflicts with legacy critic dimension")
    stats, actor, critic = params
    if actor["params"]["hidden_0"]["kernel"].shape != (123, 128):
        raise ValueError("Actor input kernel mismatch")
    if critic["params"]["hidden_0"]["kernel"].shape != (dimension, 128):
        raise ValueError("Critic input kernel mismatch")
    for field in ("mean", "std", "summed_variance"):
        values = getattr(stats, field)
        if values["state"].shape != (123,) or values["privileged_state"].shape != (dimension,):
            raise ValueError("Observation statistics mismatch")
    return context
