"""Audit paired S18 rollouts and compare preselected reference strategies."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

from scipy.stats import binomtest

from probe_s17_ball import save_json
from probe_s18_retarget import BOUNDS, DEV, GEOMETRY, PRELOADS, PRIMARY_BOUND, TEST, choose, summarize
from s17_ball import DT
from s17_formal_control import SINGLE


def load_run(path, seeds, candidates):
    branches = {(False, 0.), *((True, bound) for bound in BOUNDS)}
    expected = {(a, b, seed, pushed, bound) for a, b in candidates for seed in seeds
                for pushed, bound in branches}
    indexed = {}
    with (path / "episodes.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            key = tuple(row[field] for field in ("thumb", "opposing", "seed", "pushed", "bound"))
            if key not in expected or key in indexed:
                raise ValueError(f"Unexpected or duplicate rollout: {key}")
            if ("numerical_ok" not in row and row["realized_rad"] > row["bound"] + 1e-12
                    and row["elapsed_sec"] < SINGLE[0] * DT and row["request_rad"] == 0.
                    and not row["delivery"] and not row["recovery"] and not row["corrections_enabled"]):
                # P01 logged data.ctrl after the simulator aborted, without
                # a separate numerical flag. Keep those outcomes as failures.
                row["pre_pulse_reset"] = True
                row["realized_rad"] = 0.
            if not 0. <= row["realized_rad"] <= row["bound"] + 1e-12:
                raise ValueError(f"Realized command exceeded its residual limit: {key}")
            if row["recovery"] and not (row["ready"] and row["applied"] and row["quality"]
                                        and row["recovery_sec"] <= .6 + 1e-12):
                raise ValueError(f"Invalid recovery: {key}")
            indexed[key] = row
    if indexed.keys() != expected:
        raise ValueError(f"Missing rollouts in {path}: {len(expected) - len(indexed)}")
    return indexed


def selection_summary(path):
    candidates = [(a, b) for a in PRELOADS for b in PRELOADS]
    data = load_run(path, DEV, candidates)
    metrics = summarize(data.values())
    selection = choose(metrics)
    old = json.loads((path / "selection.json").read_bytes())
    if old != {key: list(value) for key, value in selection.items()}:
        raise ValueError("Selection disagrees with development records")
    by_candidate = defaultdict(dict)
    for row in metrics:
        key = (row["thumb"], row["opposing"])
        by_candidate[key][(row["pushed"], row["bound"])] = row
    nominal_best = by_candidate[selection["nominal"]][False, 0.]["delivery"]
    eligible = [key for key, values in by_candidate.items() if values[False, 0.]["delivery"] == nominal_best]
    selection["pooled"] = max(eligible, key=lambda key: (
        sum(by_candidate[key][True, bound]["recovered"] for bound in BOUNDS[1:]),
        -by_candidate[key][False, 0.]["median_strain"], key == GEOMETRY))
    rows = []
    for key in candidates:
        diag = by_candidate[key]
        rows.append(dict(thumb=key[0], opposing=key[1], eligible=key in eligible,
                         nominal=diag[False, 0.]["delivery"],
                         **{f"recovery_{bound:.2f}": diag[True, bound]["recovered"] for bound in BOUNDS}))
    return selection, rows, sum(row.get("pre_pulse_reset", False) for row in data.values())


def paired(data, seeds, tested, control, pushed, bound):
    outcome = "recovery" if pushed else "delivery"
    a = [data[(*tested, seed, pushed, bound)][outcome] for seed in seeds]
    b = [data[(*control, seed, pushed, bound)][outcome] for seed in seeds]
    wins = sum(x and not y for x, y in zip(a, b, strict=True))
    losses = sum(y and not x for x, y in zip(a, b, strict=True))
    return dict(test=sum(a), control=sum(b), gained=wins, lost=losses, count=len(a),
                exact_p=float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.)


def confirmation(path, selections):
    protocol = json.loads((path / "protocol.json").read_text())
    locked = Path(protocol["selection"])
    raw = locked.read_bytes()
    if (hashlib.sha256(raw).hexdigest() != protocol["selection_sha256"]
            or json.loads(raw) != {key: list(value) for key, value in selections.items()}):
        raise ValueError("Confirmation was run with a different selection")
    indexed = load_run(path, TEST, set(selections.values()))
    results = {}
    for key, candidate in selections.items():
        results[key] = dict(nominal=sum(indexed[(*candidate, seed, False, 0.)]["delivery"] for seed in TEST),
                            **{f"recovery_{bound:.2f}": sum(indexed[(*candidate, seed, True, bound)]["recovery"]
                                                            for seed in TEST) for bound in BOUNDS})
    conditional = {f"{bound:.2f}": {
        baseline: paired(indexed, TEST, selections[f"recovery_{bound:.2f}"], selections[baseline], True, bound)
        for baseline in ("geometry", "nominal", "pooled")} for bound in BOUNDS[1:]}
    return dict(results=results, paired_recovery=conditional, primary_bound=PRIMARY_BOUND,
                rollouts=len(indexed), numerical_failures=sum(not row["numerical_ok"] for row in indexed.values()),
                max_realized_rad={f"{bound:.2f}": max(row["realized_rad"] for row in indexed.values()
                                                       if row["pushed"] and row["bound"] == bound)
                                  for bound in BOUNDS},
                primary_nominal={baseline: paired(indexed, TEST, selections[f"recovery_{PRIMARY_BOUND:.2f}"],
                                                 selections[baseline], False, 0.) for baseline in ("geometry", "nominal")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    selections, rows, resets = selection_summary(args.development)
    selection_file = args.output / "choices.json"
    save_json(selection_file, selections)
    with (args.output / "profiles.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = dict(selections=selections, development=str(args.development), pre_pulse_resets=resets,
                  development_sha256=hashlib.sha256((args.development / "episodes.jsonl").read_bytes()).hexdigest())
    if args.confirmation:
        result["confirmation"] = confirmation(args.confirmation, selections)
    save_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
