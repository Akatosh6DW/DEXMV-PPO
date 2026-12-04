"""Render fixed-checkpoint S17 held-out cases with force provenance."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np

from evaluate_s17_effective_friction import effective_model, run_case
from probe_s17_ball import load_plan, save_json
from run_s17_formal import PLAN, RUN, eval_tasks, load_protocol, read_json, sha
from s17_ball import BallGrasp, DT
from s17_formal_control import MATERIALS, METHODS, PUSH_STEPS
from s17_formal_replay import condition_args, evaluate_one, load_layers


def select_jobs(material):
    tasks = {case[0]:case for case in eval_tasks(material)}
    for method in METHODS:
        name = f"{method}_s0_adapt/{PUSH_STEPS:09d}"
        for condition in ("nominal", "single", "compound"):
            yield tasks[f"{name}/{condition}"]
    for condition in ("nominal", "compound"):
        yield tasks[f"reference/{condition}"]
    for arm in ("course", "matched"):
        yield tasks[f"{arm}_s0_p2/nominal"]


def audit_videos(material, sources):
    """Check provenance and force overlays against the held-out episode and trace."""
    folder = RUN/"videos"/material
    index = read_json(folder/"index.json")
    selected = list(select_jobs(material))
    if [row["case"] for row in index] != [job[0] for job in selected]:
        raise ValueError(f"Wrong replay selection for {material}")
    for row, (_, condition, *_) in zip(index, selected):
        effective = condition == "compound"
        key = ("effective/" if effective else "") + row["case"]
        evaluation = RUN/material/("heldout_effective_friction" if effective else "heldout")
        evidence = evaluation/row["case"]/"episodes.json"
        video = folder/row["video"]
        trace_path = video.parent/"trajectory.npz"
        if (sha(video) != row["video_sha256"] or sha(trace_path) != row["trace_sha256"]
            or sha(evidence) != sources[key]["episodes_sha256"]
            or row["episode_source_sha256"] != sources[key]["episodes_sha256"]):
            raise ValueError(f"Replay evidence changed: {video}")
        metric = "delivery" if condition == "nominal" else "sustained"
        episodes = read_json(evidence)
        expected = next((ep for ep in episodes if ep[metric]), episodes[0])
        if (row["metric"], row["seed"], row["passed"]) != (metric, expected["seed"], expected[metric]):
            raise ValueError(f"Replay does not represent the selected held-out episode: {video}")
        meta = read_json(video.with_suffix(".json"))
        with np.load(trace_path) as trace:
            forces = trace["impulse_ns"]/DT
            frames = np.flatnonzero(np.linalg.norm(forces, axis=1) > 0).tolist()
            if ([sample["frame"] for sample in meta["samples"]] != frames
                or not np.isclose(trace["time"][-1], expected["simulated_sec"])):
                raise ValueError(f"Video event frames disagree with the replay: {video}")
            for sample in meta["samples"]:
                i = sample["frame"]
                start = np.asarray(sample["origin_world_m"])
                offset = np.asarray(sample["end_world_m"]) - start
                if (not np.allclose(sample["force_world_n"], forces[i])
                    or not np.allclose(start, trace["center"][i])
                    or not np.allclose(offset, forces[i]*.01)
                    or not np.isclose(sample["display_time_sec"], trace["time"][i])):
                    raise ValueError(f"Force vector disagrees with the replay: {video} frame {i}")
    return len(index)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--material", choices=MATERIALS)
    parser.add_argument("--output", type=Path, default=RUN/"videos")
    args = parser.parse_args()
    load_protocol()
    for material in ((args.material,) if args.material else MATERIALS):
        lock = RUN/material/"evaluation_lock.json"
        if read_json(RUN/material/"evaluation_complete.json")["lock_sha256"] != sha(lock):
            raise ValueError(f"Complete checked evaluation required: {material}")
        verified = read_json(lock)["weights"]
        output = args.output/material
        output.mkdir(parents=True, exist_ok=True)
        index = output/"index.json"
        selected = list(select_jobs(material))
        if index.is_file():
            existing = read_json(index)
            if ([row["case"] for row in existing]==[entry[0] for entry in selected]
                and all((output/row["video"]).is_file() and sha(output/row["video"])==row["video_sha256"]
                        and (output/row["video"]).with_suffix(".json").is_file() for row in existing)):
                continue
        rows = []
        for case, condition, method, checkpoint, parent, incremental, linear in selected:
            for path in (checkpoint,parent):
                if path is not None and sha(path)!=verified[str(path.relative_to(RUN))]:
                    raise ValueError(f"Unexpected policy for {case}")
            effective = condition=="compound"
            evidence = RUN/material/("heldout_effective_friction" if effective else "heldout")/case/"episodes.json"
            scored = read_json(evidence)
            metric = "delivery" if condition=="nominal" else "sustained"
            example = next((ep for ep in scored if ep[metric]),scored[0])
            seed = example["seed"]
            config = (str(PLAN),material,condition,method,load_layers(checkpoint),load_layers(parent),
                      seed,True,incremental,1.,linear)
            replay, trace = (run_case if effective else evaluate_one)(config)
            if replay[metric] != example[metric] or replay["simulated_sec"] != example["simulated_sec"]:
                raise ValueError(f"Video case does not reproduce: {case}, {seed}")
            entry = output/case.replace("/","_")
            entry.mkdir(exist_ok=True)
            plan = load_plan(PLAN)
            model = effective_model(plan,material) if effective else BallGrasp(plan,**condition_args(material,condition))
            root = ET.fromstring(model.xml)
            if effective:
                for node in root.findall(".//worldbody//geom"):
                    if node.get("name"):
                        friction = model.model.geom(node.get("name")).friction
                        node.set("friction"," ".join(f"{x:.12g}" for x in friction))
            (entry/"model.xml").write_text(ET.tostring(root,encoding="unicode"))
            path = entry/"trajectory.npz"
            np.savez_compressed(path,**trace)
            video = entry/"grasp.mp4"
            subprocess.run([sys.executable,"scripts/render_s17_ball.py",str(entry),"0",str(video),
                            "--trace",str(path),"--force-overlay"],check=True,
                            env=dict(os.environ,MUJOCO_GL="egl"))
            rows.append(dict(case=case, seed=seed, metric=metric, passed=example[metric],
                episode_source_sha256=sha(evidence), video=str(video.relative_to(output)),
                video_sha256=sha(video), trace_sha256=sha(path)))
        save_json(index,rows)


if __name__=="__main__":
    main()
