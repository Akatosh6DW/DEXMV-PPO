"""Fixed-state actor-layer interventions, not closed-loop performance evidence."""

import argparse
import copy
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from run_s14_job import runner
from run_s14_phase_guard import load_base
from s13_runtime import digest, write_json


def mixed_actor(base, updated, part):
    if part not in ("hidden", "head"):
        raise ValueError("Choose hidden or head")
    names = {"hidden_0", "hidden_1", "hidden_2"}
    if set(base["params"]) != names or set(updated["params"]) != names:
        raise ValueError("Expected the registered three-layer actor")
    result = copy.deepcopy(base)
    for name in names:
        if (name == "hidden_2") == (part == "head"):
            result["params"][name] = copy.deepcopy(updated["params"][name])
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p.add_argument("--traces", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    parent = load_base(args.parent, args.input)
    net = runner.network_factory({"state": (123,), "privileged_state": (140,)}, 17)

    @jax.jit
    def targets(actor, observations):
        logits = net.policy_network.apply(parent[0], actor, {"state": observations})
        return .08*jp.tanh(logits[..., :17])

    banks = []
    for path in args.traces:
        with np.load(path) as trace:
            active = trace["active"].astype(bool)
            if trace["obs"].shape != (*active.shape, 123) or active.shape[1] != 800:
                raise ValueError("Expected complete saved 40-second actor-state trajectories")
            phase = np.broadcast_to(np.arange(800)[None, :] < 60, active.shape)
            for label, mask in (("acquisition", active & phase), ("holding", active & ~phase)):
                if mask.any():
                    obs = trace["obs"][mask]
                    banks.append((str(path), label, obs, np.asarray(targets(parent[1], obs))))
    rows = []
    for checkpoint in args.checkpoints:
        updated = load_base(checkpoint, args.input)
        actors = dict(full=updated[1], hidden_only=mixed_actor(parent[1], updated[1], "hidden"),
                      head_only=mixed_actor(parent[1], updated[1], "head"))
        for path, phase, obs, baseline in banks:
            delta = {name:np.asarray(targets(actor, obs))-baseline for name, actor in actors.items()}
            row = dict(checkpoint=str(checkpoint), trace=path, phase=phase, states=len(obs),
                rms_difference_rad={name:float(np.sqrt(np.mean(value**2))) for name,value in delta.items()},
                per_joint_rms_difference_rad={name:np.sqrt(np.mean(value**2, axis=0)).tolist()
                                             for name,value in delta.items()},
                nonlinear_interaction_rms_rad=float(np.sqrt(np.mean(
                    (delta["full"]-delta["hidden_only"]-delta["head_only"])**2))))
            rows.append(row)
            print(checkpoint.parent.name, path, phase, row["rms_difference_rad"], flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/"actor_drift.json", dict(rows=rows, backend=jax.default_backend(),
        source_sha256=digest(Path(__file__)), parent_sha256=digest(args.parent),
        input_sha256={str(path):digest(path) for path in [*args.checkpoints, *args.traces]},
        scope="Fixed recorded states; no simulation, no learning, no causal success attribution",
        residual_bound_rad=.08, observation_normalization=False,
        warning="Layer effects need not add linearly; mixed actors are not released or evaluated policies"))


if __name__ == "__main__":
    main()
