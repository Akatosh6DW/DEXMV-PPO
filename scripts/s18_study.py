"""Collect, train, and evaluate the locked learned S18 reference experiment."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

from probe_s17_ball import save_json
from s12_physics_pool import PhysicsPool
from s18_physics import CAPS, CANDIDATES, CONTEXTS, START, STUDY, TEST, TRAIN, VALID
from s17_ball import MAX_STRAIN, OUT
from train_s17_soft_repair import PLAN, check_hand


SPLITS = {"train": (TRAIN, tuple(range(600000, 600008))), "valid": (VALID, tuple(range(610000, 610004))),
          "test": (TEST, tuple(range(620000, 620016)))}
FITS = ("nominal", "pooled", "budget", "phase")
METHODS = ("original", "robust_fixed", *FITS, "phase_guard")
FIT_SEEDS = (801, 802, 803)
FEATURES = 8
TIGHT_CAPS = (.001, .0025)
EVAL_CAPS = (*TIGHT_CAPS, *CAPS)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv_write(path, rows):
    if rows:
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def policy_weights(path):
    with np.load(path, allow_pickle=False) as weights:
        return tuple((weights[f"w{i}"], weights[f"b{i}"]) for i in range(3))


def fit_features(candidate, cap, soft, young, friction, force_ratio, pulses, ablation):
    thumb, opponent = CANDIDATES[candidate]
    budget = 0. if ablation in ("nominal", "pooled") else cap / max(CAPS)
    return np.array([thumb / .30, opponent / .30, float(soft), young / 10000.,
                     friction, force_ratio, pulses / 3., budget], dtype=np.float32)


def features(name, candidate, cap, ablation):
    cfg = CONTEXTS[name]
    return fit_features(candidate, cap, cfg.young is not None, cfg.young or 0., cfg.friction,
                        cfg.force / (.8 if cfg.young is not None else 3.75), cfg.count, ablation)


def _json_bytes(value):
    return json.dumps(value, sort_keys=True).encode()


def run_profiles(output, specs, policy, workers, mode, upstream, resume):
    sidecar = dict(mode=mode, cases=specs, policy=str(policy), policy_sha256=digest(policy),
                   plan=str(PLAN), plan_sha256=digest(PLAN), hand=check_hand(), upstream=upstream)
    protocol = output / "protocol.json"
    results = output / "profiles.jsonl"
    if not resume:
        output.mkdir(parents=True)
        save_json(protocol, sidecar)
    elif (output / "complete.json").exists() or _json_bytes(sidecar) != _json_bytes(json.loads(protocol.read_bytes())):
        raise ValueError("Changed protocol or already complete")
    done = [json.loads(line) for line in results.open()] if resume and results.exists() else []
    if [row["spec"] for row in done] != json.loads(_json_bytes(specs[:len(done)])):
        raise ValueError("Saved partial profiles differ from the locked order")
    weights = policy_weights(policy)
    pool = PhysicsPool({}, workers, Path(__file__).with_name("s18_physics.py"))
    try:
        with results.open("a" if resume else "x") as stream:
            for lo in range(len(done), len(specs), 2 * workers):
                batch = specs[lo:lo + 2 * workers]
                tasks = [(name, candidate, seed, caps, weights) for name, candidate, seed, caps in batch]
                for spec, rollouts in zip(batch, pool.map("eval", tasks), strict=True):
                    seen = [(row["pushed"], row["cap"]) for row in rollouts]
                    if seen != [(False, 0.), *((True, cap) for cap in spec[-1])]:
                        raise ValueError("Rollout branch mismatch")
                    if any(row["max_residual_rad"] > row["cap"] + 1e-10 for row in rollouts):
                        raise ValueError(f"Physical action escaped its bounds in {spec}")
                    record = dict(spec=spec, rollouts=rollouts)
                    stream.write(json.dumps(record) + "\n")
                    done.append(record)
                stream.flush()
                print(f"{mode}: {len(done)}/{len(specs)} profiles", flush=True)
    finally:
        pool.close()
    flat = [row for profile in done for row in profile["rollouts"]]
    save_json(output / "complete.json", dict(profiles=len(done), episodes=len(flat),
              valid_recovery=sum(row["sustained"] for row in flat),
              valid_delivery=sum(row["delivery"] for row in flat if not row["pushed"]),
              numerical_failures=sum(not row["numerical_ok"] for row in flat),
              candidate_prefixes=len(done), replay_control_steps=sum(min(p["rollouts"][0]["through_tick"], START)
              + sum(max(0, r["through_tick"] - START) for r in p["rollouts"]) for p in done),
              files={name: digest(output / name) for name in ("protocol.json", "profiles.jsonl")}))


def read_profiles(path):
    done = json.loads((path / "complete.json").read_bytes())
    for name, expected in done["files"].items():
        if digest(path / name) != expected:
            raise ValueError(f"Profile integrity failed for {path / name}")
    with (path / "profiles.jsonl").open() as stream:
        return [json.loads(row) for row in stream]


def index(profiles):
    raw = [row for profile in profiles for row in profile["rollouts"]]
    keyed = {(r["context"], r["seed"], r["candidate"], r["pushed"], r["cap"]): r for r in raw}
    if len(keyed) != len(raw):
        raise ValueError("Duplicate simulation case")
    return keyed


def model_arrays(keyed, mode):
    x, y = [], []
    for (name, seed, candidate, pushed, cap), r in keyed.items():
        if not pushed or cap == 0.:
            continue
        supported = keyed[name, seed, candidate, False, 0.]
        x.append(features(name, candidate, cap, mode))
        y.append([supported["delivery"], r["sustained"], *(v > MAX_STRAIN for v in r["phase_strain"])])
    return np.asarray(x, np.float32), np.asarray(y, np.float32)


def probabilities(weights, xx):
    for j, (w, b) in enumerate(weights):
        xx = xx @ w.T + b
        if j != len(weights)-1:
            xx = np.tanh(xx)
    return 1. / (1. + np.exp(-np.clip(xx, -60, 60)))


def choose_from_features(weights, xx, mode):
    pred = probabilities(weights, xx)
    if mode == "nominal":
        score = pred[:, 0]
    else:
        score = pred[:, 0] * pred[:, 1]
        if mode in ("phase", "phase_guard"):
            score *= 1. - .25 * np.max(pred[:, 2:], axis=1)
        if mode == "phase_guard":
            score[pred[:, 0] < pred[0, 0] - .025] = -np.inf
    return int(np.argmax(score))


def pick(weights, name, cap, mode):
    xx = np.stack([features(name, cid, cap, mode) for cid in range(len(CANDIDATES))])
    return choose_from_features(weights, xx, mode)


def validate_choice(keyed, choices):
    cells = sorted({(name, seed, cap) for name, seed, candidate, pushed, cap in keyed if pushed and cap > 0.})
    result = [keyed[name, seed, choices[name, cap], True, cap] for name, seed, cap in cells]
    nominal = [keyed[name, seed, choices[name, cap], False, 0.] for name, seed, cap in cells]
    return dict(success=sum(r["sustained"] for r in result), nominal=sum(r["delivery"] for r in nominal),
                cases=len(cells), strain_rejects=sum(max(r["phase_strain"]) > MAX_STRAIN for r in result))


def merged_label_bank(base, tight):
    bank = index(read_profiles(base))
    extra = index(read_profiles(tight))
    for key, row in extra.items():
        if key[3] and key[-1] in TIGHT_CAPS:
            if (key[0], key[1], key[2], False, 0.) not in bank:
                raise ValueError("Tight limits must reuse existing paired reference cases")
            bank[key] = row
    return bank


def train_rankers(train, valid, tight_train, tight_valid, output):
    import torch
    from torch import nn
    import torch.nn.functional as F

    paths = dict(train=train, valid=valid, tight_train=tight_train, tight_valid=tight_valid)
    train, valid = merged_label_bank(train, tight_train), merged_label_bank(valid, tight_valid)
    if set(name for name, *_ in train) != set(TRAIN) or set(name for name, *_ in valid) != set(VALID):
        raise ValueError("Training and validation physics contexts must be disjoint")
    output.mkdir(parents=True)
    torch.set_num_threads(1)
    rows = []
    files = {}
    counts = Counter()
    for (name, _, candidate, pushed, cap), row in train.items():
        if pushed and cap > 0.:
            counts[candidate] += row["sustained"]
    fixed = max(range(len(CANDIDATES)), key=lambda i: counts[i])
    for mode in FITS:
        x, y = map(torch.from_numpy, model_arrays(train, mode))
        for fit_seed in FIT_SEEDS:
            torch.manual_seed(fit_seed)
            model = nn.Sequential(nn.Linear(FEATURES, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 5))
            opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
            task_weight = torch.tensor({"nominal": [1, 0, 0, 0, 0], "pooled": [1, 1, 0, 0, 0],
                                        "budget": [1, 1, 0, 0, 0], "phase": [1, 1, .35, .35, .35]}[mode])
            curve = []
            best = None
            best_weights = None
            for epoch in range(61):
                if epoch:
                    for ids in torch.randperm(len(x)).split(64):
                        loss = (F.binary_cross_entropy_with_logits(model(x[ids]), y[ids], reduction="none")
                                * task_weight).sum(dim=-1).mean()
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                if epoch % 10:
                    continue
                weights = [(layer.weight.detach().numpy().copy(), layer.bias.detach().numpy().copy())
                           for layer in model if isinstance(layer, nn.Linear)]
                choices = {(name, cap): pick(weights, name, cap, mode) for name, cap in product(VALID, EVAL_CAPS)}
                row = dict(mode=mode, seed=fit_seed, epoch=epoch, **validate_choice(valid, choices))
                rows.append(row)
                curve.append(row)
                if epoch and (best is None or (row["success"], row["nominal"]) > (best["success"], best["nominal"])):
                    best, best_weights = row, weights
            blob = {f"{label}{i}": v for i, layer in enumerate(best_weights)
                    for label, v in zip(("w", "b"), layer, strict=True)}
            path = output / f"{mode}_{fit_seed}.npz"
            np.savez_compressed(path, **blob)
            files[path.name] = dict(sha256=digest(path), chosen=best, first=curve[0], last=curve[-1],
                                    max=max(curve, key=lambda r: r["success"]), best_step=best["epoch"])
            print(f"{mode} seed={fit_seed}: first {curve[0]['success']}, selected {best['success']}, last {curve[-1]['success']}", flush=True)
    csv_write(output / "metrics.csv", rows)
    save_json(output / "rankers.json", dict(weights=files, training_labels=len(x), robust_fixed=fixed,
              data={name: dict(path=str(path), sha256=digest(path/"profiles.jsonl")) for name, path in paths.items()},
              comparison=METHODS, caps=EVAL_CAPS))


def select(rankers, fit_seed):
    artifact = json.loads((rankers / "rankers.json").read_bytes())
    weights = {}
    for name in FITS:
        filename = f"{name}_{fit_seed}.npz"
        path = rankers / filename
        if digest(path) != artifact["weights"][filename]["sha256"]:
            raise ValueError(f"Ranker changed: {path}")
        weights[name] = policy_weights(path)
    rows = [dict(context=name, cap=cap, original=0, robust_fixed=artifact["robust_fixed"],
                 phase_guard=pick(weights["phase"], name, cap, "phase_guard"),
                 **{mode: pick(weights[mode], name, cap, mode) for mode in FITS})
            for name, cap in product(TEST, EVAL_CAPS)]
    return rows


def test_specs(selection):
    names, seeds = SPLITS["test"]
    table = defaultdict(set)
    for row in selection:
        for method in METHODS:
            table[row["context"], row[method]].update((0., row["cap"]))
    return [(name, candidate, seed, tuple(sorted(table[name, candidate]))) for name in names
            for candidate in sorted(c for ctx, c in table if ctx == name) for seed in seeds]


def freeze_study(rankers, output):
    from probe_s18_dexmv import CHECKPOINT, PARENT
    from run_s17_formal import load_protocol
    load_protocol()
    sources = [Path(__file__), Path(__file__).with_name("s18_physics.py"),
               Path(__file__).with_name("train_s18_recovery.py"), Path(__file__).with_name("s18_dexmv_transfer.py")]
    for fit_seed, seed in zip(FIT_SEEDS, (701, 702, 703), strict=True):
        summary = json.loads((STUDY/f"ppo_{seed}"/"summary.json").read_bytes())
        if summary["evaluation_policy"] != 8192:
            raise ValueError("Expected the fixed PPO endpoint")
        sources.append(STUDY/f"ppo_{seed}"/"policy_008192.npz")
    cylinder = json.loads((PARENT/"run_config.json").read_bytes())
    sources.extend((CHECKPOINT, Path(cylinder["input"])/"reference.npz", Path(cylinder["input"])/"model.xml"))
    label_manifest = json.loads((rankers/"rankers.json").read_bytes())["data"]
    for raw in label_manifest.values():
        data = Path(raw["path"])/"profiles.jsonl"
        if digest(data) != raw["sha256"]:
            raise ValueError(f"Changed training labels {data}")
        sources.append(data)
    payload = dict(sources={str(path.resolve()): digest(path) for path in sources},
                   rankers=str(rankers.resolve()), ranker_sha256=digest(rankers/"rankers.json"),
                   selections={str(seed): select(rankers, seed) for seed in FIT_SEEDS}, caps=EVAL_CAPS,
                   holdout=SPLITS["test"], prior_f01_verified=True)
    with output.open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)


def check_freeze(rankers):
    lock_path = STUDY/"evaluation_lock.json"
    lock = json.loads(lock_path.read_bytes())
    if lock["rankers"] != str(rankers.resolve()) or digest(rankers/"rankers.json") != lock["ranker_sha256"]:
        raise ValueError("Changed frozen ranker directory or manifest")
    for key, expected in lock["sources"].items():
        if digest(key) != expected:
            raise ValueError(f"Changed evaluation source {key}")
    return lock, digest(lock_path)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train-data", "valid-data", "tight-train-data", "tight-valid-data", "fit", "freeze", "test"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--policy", type=Path)
    p.add_argument("--seed", type=int, choices=FIT_SEEDS)
    p.add_argument("--rankers", type=Path, default=STUDY/"rankers")
    p.add_argument("--workers", type=int, default=8, choices=range(1, 9))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.mode == "fit":
        return train_rankers(STUDY/"train-data", STUDY/"valid-data", STUDY/"tight-train-data",
                             STUDY/"tight-valid-data", args.output)
    if args.mode == "freeze":
        return freeze_study(args.rankers, args.output)
    if args.policy is None:
        p.error("Physics evaluation requires a frozen --policy")
    if args.mode == "test":
        if args.seed is None:
            p.error("Test a predeclared ranking seed")
        lock, lock_sha = check_freeze(args.rankers)
        expected = STUDY/f"ppo_{args.seed - 100}"/"policy_008192.npz"
        if args.policy.resolve() != expected.resolve():
            raise ValueError("Wrong predeclared PPO weight")
        selection = lock["selections"][str(args.seed)]
        specs = test_specs(selection)
        upstream = dict(lock_sha256=lock_sha, ranked=selection, seed=args.seed)
    else:
        split = args.mode.removeprefix("tight-").split("-")[0]
        names, seeds = SPLITS[split]
        caps = TIGHT_CAPS if args.mode.startswith("tight-") else (0., *CAPS)
        specs = [(n, c, s, caps) for n, c, s in product(names, range(len(CANDIDATES)), seeds)]
        upstream = {}
    run_profiles(args.output, specs, args.policy, args.workers, args.mode, upstream, args.resume)


if __name__ == "__main__":
    main()
