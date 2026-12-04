"""Audit recorded gate opportunities, distinct from training or success claims."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from s13_runtime import digest, write_json
from s14_checkpoint_interface import motion_metadata


def gate_series(obs, active, dt, latched):
    speed = np.linalg.norm(obs[..., 71:74]/2, axis=-1)
    gain = np.where(np.arange(len(speed))*dt >= 3, np.clip((speed-.02)/.08, 0, 1), 0)
    if latched:
        gain = np.maximum.accumulate(gain)
    return speed, np.where(active, gain, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--evaluation", type=Path,
                        help="Optional completed independent evaluation of this exact checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.run/"run_config.json"
    config = json.loads(config_path.read_text())
    meta = motion_metadata(args.run, config)
    latched = meta.get("gate_memory") == "episode_running_max"
    env_path = args.run/"env_config.json"
    dt = json.loads(env_path.read_text())["ctrl_dt"]
    directory = args.run/f"step_{args.step:09d}"
    extra_inputs = []
    backend = "training_callback"
    if args.evaluation:
        evaluation_path = args.evaluation/"config.json"
        completion_path = args.evaluation/"summary.json"
        evaluation = json.loads(evaluation_path.read_text())
        if json.loads(completion_path.read_text())["status"] != "completed":
            raise ValueError("Independent evaluation is incomplete")
        if (evaluation["checkpoint_sha256"] != digest(directory/"params.pkl")
                or evaluation.get("motion_residual") != meta
                or evaluation.get("feedback_ablation")
                or evaluation["model_sha256"] != config["model_sha256"]
                or evaluation["reference_sha256"] != config["reference_sha256"]):
            raise ValueError("Independent evaluation does not match this controller")
        directory = args.evaluation
        backend = evaluation["backend"]
        extra_inputs = [evaluation_path, completion_path]
    trace_path = directory/"push960_preview.npz"
    episode_path = directory/"push960_episodes.json"
    episodes = json.loads(episode_path.read_text())
    if args.evaluation and [e["seed"] for e in episodes] != evaluation["seeds"]:
        raise ValueError("Episode order differs from recorded evaluation seeds")
    with np.load(trace_path) as data:
        trace = dict(data)
    # The evaluator saves the first cases, not hand-selected successful ones.
    if trace["obs"].shape[0] > len(episodes):
        raise ValueError("Preview count exceeds episode records")
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for i in range(trace["obs"].shape[0]):
        active = trace["active"][i].astype(bool)
        speed, gain = gate_series(trace["obs"][i], active, dt, latched)
        valid = (trace["hold"][i] > 0) & trace["alive"][i].astype(bool)
        loss = np.flatnonzero(valid[:-1] & ~valid[1:])+1
        loss = loss[(loss >= 204) & active[loss]]
        proposal_rms = .08*np.sqrt(np.mean((gain[:, None]*np.clip(trace["action"][i], -1, 1))**2, axis=-1))
        enabled = np.flatnonzero(active & (gain > 0))
        contact_loss = np.flatnonzero(active & ~valid & (np.arange(len(active)) >= 200))
        rows.append(dict(seed=episodes[i]["seed"], active_steps=int(active.sum()),
            enabled_control_steps=np.flatnonzero(gain > 0).tolist(), peak_gate=float(gain.max()),
            post_event_losses=[dict(step=int(t), pre_step_speed_m_s=float(speed[t]),
                gate=float(gain[t])) for t in loss],
            clean_sustained_success=episodes[i]["clean_sustained_post_event_success"],
            first_enabled_input_step=int(enabled[0]) if len(enabled) else None,
            first_invalid_post_push_output_step=int(contact_loss[0]) if len(contact_loss) else None,
            first_invalid_post_push_output_time_sec=float((contact_loss[0]+1)*dt) if len(contact_loss) else None,
            first_correction_input_time_sec=float(enabled[0]*dt) if len(enabled) else None,
            correction_proposal_rms_rad=float(np.sqrt(np.mean(proposal_rms[active]**2)))))
        fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout="constrained")
        before = np.arange(len(speed))*dt
        after = before+dt
        axes[0].plot(before, np.where(active, speed, np.nan), color="#157e91", label="Observed object speed")
        axes[0].axhline(.02, color="#ae4b24", ls="--", label="Gate threshold")
        axes[0].set(ylabel="Speed (m/s)")
        axes[0].legend()
        axes[1].step(before, np.where(active, gain, np.nan), where="post", color="#157e91", label="Applied correction gain")
        axes[1].set(ylabel="Gain", ylim=(-.05, 1.05))
        axes[1].legend()
        axes[2].plot(after, np.where(active, trace["hold"][i], np.nan), color="#157e91", label="Continuous strict hold")
        axes[2].scatter(after[loss], np.zeros(len(loss)), marker="x", color="#ae4b24", label="Post-push contact loss")
        axes[2].set(xlabel="Simulation time (s)", ylabel="Hold (s)")
        axes[2].legend()
        for ax in axes:
            ax.axvspan(10, 10.2, color="gray", alpha=.25)
            ax.set_xlim(0, 40)
        fig.suptitle(f"{args.run.name}: step {args.step}, seed {episodes[i]['seed']} ({backend})\n"
            "Recorded development case, not held-out evidence", fontsize=12)
        fig.savefig(args.output/f"gate_seed{episodes[i]['seed']}.png", dpi=150)
        plt.close(fig)
    write_json(args.output/"audit.json", dict(rows=rows, run=str(args.run), step=args.step,
        latched=latched, backend=backend,
        inputs={str(p):digest(p) for p in (trace_path, episode_path, config_path, env_path, *extra_inputs)},
        source_sha256=digest(Path(__file__)),
        caveat="Gate reconstructed from pre-step observations; hold belongs to resulting state. "
               "Proposal RMS is before total-action clipping, not actual joint displacement. "
               "Saved previews are not a full-batch success estimate."))
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
