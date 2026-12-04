"""Create the registered S17 result report from audited evidence."""

from argparse import ArgumentParser
import csv
from pathlib import Path

from render_s17_formal import audit_videos
from run_s17_formal import ROOT, RUN, load_protocol, read_json, sha
from s17_ball import DT
from s17_formal_control import HELDOUT, MATERIAL, MATERIALS, METHODS, REPLICATES, SINGLE, TRIPLE_STARTS

OUT = ROOT/"docs/experiments/S17/正式结果.md"
NAMES = dict(pure="纯 PPO", bc="BC 后 PPO", residual="参考 + 残差 PPO")
BALL = dict(rigid="硬球", soft="软球")


def cell(row):
    return f"{sum(row['successes'])}/{len(HELDOUT)*len(row['successes'])}"


def threshold_cell(rows):
    return " / ".join(
        f"{int(row['threshold_step']):,}（{int(row['threshold_confirmed_at']):,} 确认）"
        if row["threshold_step"] else "未达标" for row in rows)


def diagnostic_lines(data):
    endpoints = data["endpoint_diagnostics"]
    lines = [
        "### 抓持过程与接触质量", "",
        "| 方法及阶段 | 抬起 | 末尾连续抓持 | 全程接触合格 | 峰值力超限 | 穿透超限 | 应变超限 | 体积比 ≤0.05 | 仅非指腹接触超限 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    fields = ("lifted", "strict_hold", "full_quality", "force_limit_exceeded",
              "penetration_limit_exceeded", "strain_limit_exceeded", "volume_limit_exceeded",
              "forbidden_only_exceeded")
    for method in METHODS:
        for stage, label in (("base", "基础"), ("adapt", "抗扰后")):
            row = endpoints[f"{method}/{stage}/nominal"]
            metrics = " | ".join(f"{row[key]}/{row['count']}" for key in fields)
            lines.append(f"| {NAMES[method]} · {label} | {metrics} |")
    lines.extend(["", "接触超限计数可重叠。末尾连续抓持达到三秒的回合仍可能在合拢时发生超限。", "",
        "### 残差组的逐次恢复", "",
        "| 条件及阶段 | 推扰次序 | 推前抓稳 | 实际承受 | 恢复并维持 | 成功恢复时间中位数（秒） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for stage, stage_label in (("base", "基础"), ("adapt", "抗扰后")):
        for condition, label in (("single", "单推"), ("compound", "实际低摩擦三连推")):
            row = endpoints[f"residual/{stage}/{condition}"]
            for index, event in enumerate(row["events"], 1):
                recovery = event["recovery_median_sec"]
                median = f"{recovery:.2f}" if recovery is not None else "—"
                counts = " | ".join(f"{event[key]}/{row['count']}" for key in ("ready", "applied", "sustained"))
                lines.append(f"| {label} · {stage_label} | {index} | {counts} | {median} |")
    lines.extend(["", "逐脉冲恢复判据与整回合的全程质量联合决定最终成功。", "",
        "| 抗扰后单推 | 最大请求（rad） | 合成限幅后最大修正（rad） | 平均限幅比例 |",
        "| --- | ---: | ---: | ---: |"])
    for method in METHODS:
        row = endpoints[f"{method}/adapt/single"]
        lines.append(f"| {NAMES[method]} | {row['requested_max_rad']:.5f} | {row['realized_max_rad']:.5f} | "
                     f"{row['saturated_fraction']:.2%} |")
    return lines + [""]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    args = parser.parse_args()
    protocol = load_protocol()
    analysis = read_json(RUN/"analysis/results.json")
    if analysis["protocol_sha256"]!=sha(RUN/"protocol.json"):
        raise ValueError("Report requires current audited analysis")
    with (RUN/"analysis/curves.csv").open() as stream:
        curves = {(row["material"],row["method"],row["stage"],row["condition"],int(row["repeat"])):row
                  for row in csv.DictReader(stream)}
    lines = [
        "# S17 F01｜硬球和软球正式对比", "",
        "先完成硬球训练和保留测试，再完成 50 mm 同质量软球。两种材料各有三条主路线、三个训练种子，以及三阶段课程和同预算对照。"
        "每个检查点使用同一批 64 个保留初态。下表把三个训练种子的通过次数相加。", "",
        "- [冻结实验协议](正式协议.md)",
        "- [保留集学习曲线](../../../artifacts/orca_benchmark_suite/S17/F01_registered/analysis/heldout_curves.png)",
        "- [各训练种子的起终点、最佳步数和达标步数](../../../artifacts/orca_benchmark_suite/S17/F01_registered/analysis/curves.csv)",
        "- [配对分析和证据哈希](../../../artifacts/orca_benchmark_suite/S17/F01_registered/analysis/results.json)",
        "- [逐检查点接触质量](../../../artifacts/orca_benchmark_suite/S17/F01_registered/analysis/quality.csv)", "",
    ]
    for material in MATERIALS:
        data = analysis["materials"][material]
        videos = audit_videos(material, analysis["sources"][material])
        budget = analysis["budgets"][material]
        final = {row["name"]:row for row in data["final"]}
        complex_rows = {row["name"]:row for row in data["compound"]}
        config = MATERIAL[material]
        timing = "、".join(f"{step*DT:.2f}" for step in TRIPLE_STARTS)
        lines.extend([f"## {BALL[material]}", "",
            f"单推于 {SINGLE[0]*DT:.2f} s 开始，水平随机方向，力度 {config['push']} N。"
            f"低摩擦三连推于 {timing} s 沿 +X、+Y、−X 各施加 {config['triple']} N。单次推扰均持续 {SINGLE[1]*DT:.2f} s。", "",
            "| 方法 | 基础正常 | 基础单推 | 抗扰后正常 | 抗扰后单推 | 三连推前后 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for method in METHODS:
            keys = [f"{method}/{stage}/{condition}" for stage in ("base","adapt")
                    for condition in ("nominal","single")]
            numbers = [cell(final[key]) for key in keys]
            complex_cell = " → ".join(cell(complex_rows[f"{method}/{stage}"]) for stage in ("base","adapt"))
            lines.append(f"| {NAMES[method]} | "+" | ".join(numbers+[complex_cell])+" |")
        starts = [curves[material,"residual","base","nominal",i] for i in REPLICATES]
        start_total = sum(round(float(row["first"])*len(HELDOUT)) for row in starts)
        total = len(REPLICATES)*len(HELDOUT)
        lines.extend(["",
                      f"残差组从零步参考的 {start_total}/{total} 正常交付，走到基础训练末点的 "
                      f"{cell(final['residual/base/nominal'])}。"
                      "这两个数字分别给出在线训练开始时已有的抓持能力和训练后的水平。", "",
                      "正常成绩要求末尾三秒连续有效，而且全程通过接触质量门槛。单推和三连推还审查扰动前已抓稳、实际施力及恢复全过程。", "",
                      "| 配对比较 | AUC 差值 | 三个种子的差值 | 交叉重采样 95% 区间 | Holm 校正 p 值 |",
                      "| --- | ---: | --- | --- | ---: |"])
        for row in data["main_comparisons"]:
            stage = "基础交付" if row["stage"]=="base" else "抗扰增益"
            differences = ", ".join(f"{x:+.3f}" for x in row["per_repeat_difference"])
            low, high = row["crossed_bootstrap_ci95"]
            lines.append(f"| {NAMES[row['method']]} / {stage}，相对纯 PPO | "
                         f"{row['mean_difference']:+.3f} | {differences} | [{low:+.3f}, {high:+.3f}] | "
                         f"{row['holm_p']:.3f} |")
        lines.extend(["", "每列按种子 0、1、2 顺序给出首次连续两个检查点达到 75% 的交互步数。括号中是第二次确认的步数。", "",
                      "| 方法 | 基础正常交付 | 抗扰单推 |", "| --- | --- | --- |"])
        for method in METHODS:
            baseline = [curves[material,method,"base","nominal",i] for i in REPLICATES]
            adaptation = [curves[material,method,"adapt","single",i] for i in REPLICATES]
            lines.append(f"| {NAMES[method]} | {threshold_cell(baseline)} | {threshold_cell(adaptation)} |")
        lines.extend(["", *diagnostic_lines(data)])
        course = {row["name"]:row for row in data["course"]}
        lines.extend(["", "课程和完整任务对照均使用增量动作，测试均从原任务张手起点开始。", "",
                      "| 累计训练步数 | 分阶段课程 | 完整任务对照 |",
                      "| ---: | ---: | ---: |"])
        for i in range(3):
            row = course[f"course/{i}"]
            lines.append(f"| {row['steps']} | {cell(row)} | {cell(course[f'matched/{i}'])} |")
        refs = {row["name"]:row for row in data["reference"]}
        labels = {"nominal":"正常","single":"单推","compound":"三连推"}
        lines.extend(["", "| 固定参考 | 正常 | 单推 | 三连推 |", "| --- | ---: | ---: | ---: |"])
        for mode,name in (("reference","阶段内平滑合拢"),("linear_reference","相同起止时间的线性合拢")):
            lines.append(f"| {name} | "+" | ".join(cell(refs[f"{mode}/{c}"]) for c in labels)+" |")
        eq = data["zero_branch_equivalence"]
        lines.extend(["", f"零分支和同一父策略的二元结果一致 {sum(r['matched'] for r in eq)}/{sum(r['total'] for r in eq)} 场。"
            f"主试验 {budget['online_main']:,} 步，课程和匹配对照 {budget['online_curriculum']:,} 步。"
            f"从 {budget['teacher']['attempted']} 次仿真示范回放保留 {budget['teacher']['accepted']} 条，BC 共 {budget['supervised_updates']:,} 次更新。"
            f"原注册保留评测 {budget['heldout_episodes']:,} 场，实际降摩擦三连推另有 {budget['effective_friction_episodes']:,} 场。", "",
            f"训练过程另评测 {budget['development_episodes']:,} 场，累计 {budget['callback_control_steps']:,} 控制步。"
            f"各进程训练和回调的耗时相加为 {budget['summed_training_and_callback_wall_sec']/3600:.2f} 小时。", "",
            f"- [该材料的 {videos} 段视频与逐回合来源](../../../artifacts/orca_benchmark_suite/S17/F01_registered/videos/{material}/index.json)", ""])
    lines.extend([
        "## 解释边界", "",
        "学习曲线分别保留零步起点、固定末点和增益。残差零步成绩反映参考本身，BC 零步成绩含监督训练。"
        "增益 AUC 先减同组自己的零分支起点。三训练种子的精确双侧配对检验分辨率为 0.25，结果适合报告效应方向、种子敏感性和逐例的接触变化。", "",
        "参考消融改变的是两个已标注阶段之间的关节插值，两条参考共用视频阶段和几何末点。硬、软材料比较包含接触表面离散表示及正式软球低预载的差异。"
        "Orca 的接近与抬升由公共位置器执行。", "",
        "原三连推配置只改变球面的摩擦参数。MuJoCo 会用同优先级接触面中较大的摩擦系数，指腹仍占主导。"
        "在查看保留结果前另行冻结并执行了球面和碰撞侧都降到 60% 的三连推。表格采用实际降摩擦的结果，原配置的逐例结果单列。", "",
        "报告中的修正幅值为动作合成和限幅后的目标分量。关节的实际移动还受执行器跟踪、每步速率限制和物理接触的影响。", "",
        f"注册任务共 {len(protocol['jobs'])} 项，评测输入和结果文件可由分析中的记录哈希核对。",
    ])
    args.output.write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
