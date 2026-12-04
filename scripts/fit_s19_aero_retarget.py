"""Fit the S19 reference rankers on paired Aero-Hand replay labels."""

from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from label_s19_aero_retarget import CAPS, CANDIDATES, digest
from s19_ranker import fit_binary, score


def read_bank(path):
    protocol = json.loads((path/"protocol.json").read_text())
    if (protocol["candidates"] != list(range(len(CANDIDATES)))
            or protocol["candidate_specs"] != [list(c) for c in CANDIDATES]
            or protocol["caps_rad"] != list(CAPS)):
        raise ValueError(f"Incomplete or incompatible candidate bank {path}")
    rows = [json.loads(line) for line in (path/"labels.jsonl").read_text().splitlines()]
    expected = set(product(protocol["seeds"], protocol["candidates"], protocol["forces_n"]))
    actual = [(r["seed"], r["candidate"], r["force_n"]) for r in rows]
    complete = json.loads((path/"complete.json").read_text())
    if len(actual) != len(expected) or set(actual) != expected or len(actual) != complete["labels"]:
        raise ValueError(f"Wrong paired label coverage {path}")
    with np.load(path/"candidates.npz", allow_pickle=False) as data:
        bank = data["controls"]
    return protocol, rows, bank, complete["offline_physics_steps"]


def features(candidate, force):
    phase, blend, preload = CANDIDATES[candidate]
    return [phase/.2, blend, preload/.16, force/.18]


def target(row):
    cap = row["minimum_successful_tested_cap_rad"]
    return [float(row["nominal"]), *(float(cap is not None and cap <= bound) for bound in CAPS)]


def observed(rows, selected):
    selected_rows = [row for row in rows if row["candidate"] == selected]
    outcomes = np.asarray([target(row) for row in selected_rows])
    heldout = {row["seed"]: row["nominal_full_success"] for row in selected_rows}
    return dict(label_count=len(outcomes), nominal_rate=float(outcomes[:, 0].mean()),
                recovery_by_cap=outcomes[:, 1:].mean(axis=0).tolist(),
                full_count=sum(heldout.values()), full_resets=len(heldout))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("train", "valid", "config", "prior", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Expected positive epochs")
    training, train, train_bank, cost = read_bank(args.train)
    validation, valid, valid_bank, valid_cost = read_bank(args.valid)
    if set(training["seeds"]) & set(validation["seeds"]):
        raise ValueError("Training and validation seeds overlap")
    if any(training[k] != validation[k] for k in training if k != "seeds"):
        raise ValueError("The two split protocols differ outside the reset seeds")
    if (training["prior_sha256"] != digest(args.prior)
            or training["config_sha256"] != digest(args.config)):
        raise ValueError("Reference or config has changed since label collection")
    np.testing.assert_array_equal(train_bank, valid_bank)
    config = json.loads(args.config.read_text())
    with np.load(args.prior, allow_pickle=False) as data:
        np.testing.assert_array_equal(train_bank[0], data[config["residual_prior"]["ctrl_key"]])

    x = [features(row["candidate"], row["force_n"]) for row in train]
    y = [target(row) for row in train]
    forces = training["forces_n"]
    candidates = training["candidates"]
    trial_features = torch.tensor([features(candidate, force)
                                   for candidate in candidates for force in forces])
    trial_means = np.asarray([np.mean([target(row) for row in train if row["candidate"] == c], axis=0)
                              for c in candidates])
    rec_train_signal = bool(np.any(np.ptp(trial_means, axis=0) > 0))
    nom_train_signal = bool(np.ptp(trial_means[:, 0]) > 0)
    fixed = int(np.argmax(score(trial_means, "recovery")))
    args.output.mkdir(parents=True, exist_ok=False)
    fits = {}
    for mode, fallback, learn in (("original", 0, False), ("fixed", fixed, False),
                                  ("nominal", 0, nom_train_signal), ("recovery", 0, rec_train_signal)):
        chosen, ranking, loss = fallback, [], []
        if learn:
            net, loss = fit_binary(x, y, args.seed, args.epochs, mode)
            with torch.no_grad():
                predicted = torch.sigmoid(net(trial_features)).numpy()
            ranking = score(predicted.reshape(len(candidates), len(forces), -1).mean(axis=1), mode)
            chosen = int(np.argmax(ranking))
            ranking = ranking.tolist()
            weights = {name: value.detach().cpu().numpy() for name, value in net.state_dict().items()}
            np.savez_compressed(args.output/f"{mode}_network.npz", **weights)
        path = args.prior.resolve()
        if chosen != 0:
            path = args.output.resolve()/f"{mode}_reference.npz"
            np.savez_compressed(path, **{config["residual_prior"]["ctrl_key"]: train_bank[chosen]})
        config["residual_prior"]["dataset_path"] = str(path)
        (args.output/f"{mode}_env.json").write_text(json.dumps(config, indent=2)+"\n")
        fits[mode] = dict(candidate=chosen, fitted=learn, ranking=ranking, loss=loss,
                          training=observed(train, chosen), validation=observed(valid, chosen),
                          reference_sha256=digest(path))
        print(mode, fits[mode]["candidate"], fits[mode]["validation"], flush=True)
    result = dict(environment=training["environment"], physics_steps_train=cost,
                  physics_steps_validation=valid_cost, modes=fits, config_sha256=training["config_sha256"],
                  prior_sha256=training["prior_sha256"], seed=args.seed, epochs=args.epochs,
                  splits={name: digest(path/"labels.jsonl")
                          for name, path in (("train", args.train), ("validation", args.valid))})
    (args.output/"fit.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
