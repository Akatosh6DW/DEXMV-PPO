"""Fit paired nominal and recovery reference selectors for the registered S17 balls."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from s19_ball_recovery_labels import CAPS, MAPPINGS, PROFILES
from s19_ranker import fit_binary, score
from train_s17_formal import PLAN


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_complete(directory):
    path = directory/'labels.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    meta = json.loads((directory/'complete.json').read_text())
    keys = {(row['context'], row['candidate'], row['seed']) for row in rows}
    candidates, contexts, seeds = (sorted({key[i] for key in keys}) for i in (1, 0, 2))
    if (not rows or len(rows) != len(keys) or len(rows) != meta['labels']
            or len(rows) != len(candidates)*len(contexts)*len(seeds)):
        raise ValueError(f'Incomplete or unpaired label bank: {directory}')
    return rows, candidates, contexts, seeds


def features(context, candidate):
    delay, thumb, fingers, approach = MAPPINGS[candidate]
    p = PROFILES[context]
    return [delay/.3, thumb/.3, fingers/.3, approach/.6, float(p.young is not None),
            (p.young or 0.)/10000., p.friction, p.force/4., (min(p.ticks)-120)/20.]


def targets(row):
    cap = row['minimum_successful_tested_cap_rad']
    return [float(row['nominal']['delivery']), *(float(cap is not None and cap <= bound) for bound in CAPS)]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--valid', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=731)
    parser.add_argument('--epochs', type=int, default=100)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Use at least one training epoch')
    train, candidates, contexts, training_seeds = read_complete(args.train)
    validation, valid_candidates, valid_contexts, validation_seeds = read_complete(args.valid)
    if (candidates != valid_candidates or contexts != valid_contexts or 0 not in candidates
            or set(training_seeds) & set(validation_seeds)):
        raise ValueError('Need common candidate/context panels and disjoint reset seeds')
    args.output.mkdir(parents=True, exist_ok=False)
    x = [features(row['context'], row['candidate']) for row in train]
    y = [targets(row) for row in train]
    by_candidate = np.stack([np.mean([targets(row) for row in train if row['candidate'] == i], axis=0)
                             for i in candidates])
    fixed = candidates[int(np.argmax(score(by_candidate, 'recovery')))]
    record = dict(version='S19-ball-map-1', source_sha256=digest(PLAN), training_rows=len(train),
                  validation_rows=len(validation), train_labels_sha256=digest(args.train/'labels.jsonl'),
                  valid_labels_sha256=digest(args.valid/'labels.jsonl'), candidates=candidates,
                  contexts=contexts, caps_rad=CAPS, seed=args.seed, epochs=args.epochs, methods={})
    for mode in ('original', 'fixed', 'nominal', 'recovery'):
        if mode in ('nominal', 'recovery'):
            net, history = fit_binary(x, y, args.seed, args.epochs, mode)
            predictions = {}
            with torch.no_grad():
                for context in contexts:
                    values = net(torch.tensor([features(context, i) for i in candidates]))
                    predictions[context] = score(torch.sigmoid(values).numpy(), mode).tolist()
            chosen = {ctx: candidates[int(np.argmax(values))] for ctx, values in predictions.items()}
            params = {name: value.detach().numpy() for name, value in net.state_dict().items()}
            np.savez_compressed(args.output/f'{mode}_network.npz', **params)
        else:
            history, predictions = [], {}
            chosen = dict.fromkeys(contexts, 0 if mode == 'original' else fixed)
        counts = {}
        for context, selected in chosen.items():
            outcomes = np.asarray([targets(row) for row in validation
                                   if row['context'] == context and row['candidate'] == selected])
            counts[context] = dict(n=len(outcomes), nominal=int(outcomes[:, 0].sum()),
                                   recovered_by_cap=outcomes[:, 1:].sum(axis=0).astype(int).tolist())
        record['methods'][mode] = dict(by_context=chosen, mapping={k: MAPPINGS[v] for k, v in chosen.items()},
                                        fit_loss=history, predictions=predictions, validation=counts)
        print(mode, chosen, counts, flush=True)
    (args.output/'fit.json').write_text(json.dumps(record, indent=2)+'\n')


if __name__ == '__main__':
    main()
