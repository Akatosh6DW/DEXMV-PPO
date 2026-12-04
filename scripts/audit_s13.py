"""Audit E0-E2 artifacts, budgets, data lineage, and gate evidence."""

import csv
import hashlib
import json
from pathlib import Path
from importlib import metadata

import yaml

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"artifacts/orca_benchmark_suite/S13"


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read_csv(path):return list(csv.DictReader(path.open()))
def read_json(path):return json.loads(path.read_text())


def main():
    checks=[]
    def check(name,value,detail):
        checks.append(dict(check=name,passed=bool(value),detail=detail))
    env=read_json(OUT/"E0/environment.json")
    check("runtime_is_frozen_3.5",metadata.version("mujoco")==env["packages"]["mujoco"]=="3.5.0",env["packages"])
    replay=read_csv(OUT/"E0/snapshot_replay_check.csv")
    check("full_state_replay",len(replay)==16 and all(r["all_state_leaves_identical"]=="True" and float(r["max_abs_error"])==0 for r in replay),dict(snapshots=len(replay)))
    check("frozen_controller_evaluations",len(read_csv(OUT/"E0/frozen_policy_evaluation.csv"))==32,"2 tasks x 4 controllers x 4 audit seeds")
    protocol=yaml.safe_load((OUT/"E1/disturbance_protocol.yaml").read_text())
    check("corrected_actual_tactile_flag",protocol["observation"]["tactile_actor_enabled"] is True,"Actual snapshots and OrcaAcquisitionGrasp, not base-class defaults")
    original=OUT/"E1/disturbance_protocol_metadata_v1.yaml"
    if not original.exists():original=OUT/"E1/disturbance_protocol.yaml"
    check("original_protocol_lineage",sha(original)==read_json(OUT/"E2/preregistered_protocol.json")["protocol_sha256"],str(original.relative_to(OUT)))
    for rel,h in protocol["source_files"].items():
        check("calibration_input_hash",sha(OUT/rel)==h,rel)
    total_control=0;total_physics=0
    for name in ("E0","E0_update_timing","E1","E1_push_extension","E1_push_extension2","E1_push_extension3","E1_push_extension4","E2","E2_validation"):
        folder=OUT/name;summary=read_json(folder/"summary.json");cost=read_csv(folder/"throughput.csv")
        count=sum(int(r["control_steps"]) for r in cost);phys=sum(int(r["physics_substeps"]) for r in cost)
        check("cost_accounting",count==summary["control_steps"] and phys==count*10==summary["physics_substeps"],dict(stage=name,control_steps=count))
        total_control+=count;total_physics+=phys
    timing=read_json(OUT/"E0_update_timing/summary.json")
    check("actual_isolated_ppo_update_timing",timing["ppo_updates"]==8 and timing["parameters_discarded"] and
        timing["production_policy_unchanged"] and all(v>0 for v in timing["changed_parameter_l2"].values()),timing)
    timing_cost=read_csv(OUT/"E0_update_timing/throughput.csv")
    check("ppo_update_cost_separate",sum(int(r["ppo_updates"]) for r in timing_cost)==8 and
        all(int(r["control_steps"])==0 for r in timing_cost if r["stage"]=="ppo_update"),"Eight synchronized updates, no simulation steps charged to gradients")
    all_anchors=[]
    for name in ("E2","E2_validation"):
        folder=OUT/name;manifest=read_json(folder/"anchors_manifest.json")
        anchors=manifest["anchors"];all_anchors.extend(anchors)
        check("complete_anchor_manifest",manifest["complete"],name)
        for entry in anchors:
            check("snapshot_hash",sha(folder/entry["snapshot"])==entry["snapshot_sha256"],entry["anchor_id"])
        config=read_json(folder/"preregistered_protocol.json")
        for file,h in config["source_sha256"].items():check("source_hash",sha(ROOT/"scripts"/file)==h,file)
        rollouts=read_csv(folder/"probe_rollouts.csv");labels=read_csv(folder/"direction_labels.csv")
        keys={(r["anchor_id"],r["direction_id"],r["sign"],r["H"]) for r in rollouts}
        check("branch_and_prefix_completeness",len(keys)==len(rollouts)==len(anchors)*9*3 and len(labels)==len(anchors)*4*3,name)
        costs=read_csv(folder/"throughput.csv")
        direct=sum(int(r["actual_steps"]) for r in rollouts if r["H"]=="40")
        charged=sum(int(r["control_steps"]) for r in costs if r["stage"] in ("primary_probe","independent_probe","independent_probe_extra"))
        check("prefixes_not_double_charged",direct==charged,dict(stage=name,direct=direct,charged=charged))
    primary=[x for x in all_anchors if x["split"]=="primary"]
    check("64_primary_anchors",len(primary)==64 and all(sum(x["task"]==t for x in primary)==32 for t in ("S07","S08")),len(primary))
    trainseeds={x["eval_seed"] for x in primary};testseeds={x["eval_seed"] for x in all_anchors if x["split"]=="independent"}
    check("independent_seed_separation",not trainseeds&testseeds,dict(primary_unique=len(trainseeds),independent_unique=len(testseeds)))
    split=read_json(OUT/"E1/seed_split.json")
    check("final_held_out_untouched",not (trainseeds|testseeds|set(split["calibration"])|set(split["environment_audit"]))&set(split["final_held_out"]),"Final evaluation not run or used in tuning")
    gate=read_json(OUT/"E2/analysis/gate_decision.json")
    check("independent_long_validation",all(t["long_validation_split"]=="independent" and t["independent_unique_initial_seeds"]>=6 for t in gate["tasks"]),gate["tasks"])
    for file in ("E1/analysis/exploration_scale.png","E1/analysis/event_timeseries.png","E2/analysis/direction_validation.png","E2/horizon_validation.csv"):
        check("required_E0_E2_plot_or_table",(OUT/file).is_file(),file)
    result=dict(status="passed" if all(x["passed"] for x in checks) else "failed",
        checks=checks,control_steps=total_control,physics_substeps=total_physics,
        excluded_cost="Initial E0 smoke and standalone unit tests are separate development overhead, not silently billed as training.",
        mechanism_ppo_updates=0,isolated_timing_ppo_updates=8,
        scope="E0-E2 first-batch requirements; E3-E5 conditional on research evidence, not automatically complete")
    (OUT/"completion_audit.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(dict(status=result["status"],checks=len(checks),failed=[x for x in checks if not x["passed"]],
        control_steps=total_control,physics_substeps=total_physics),indent=2))
    if result["status"]!="passed":raise SystemExit(1)


if __name__=="__main__":main()
