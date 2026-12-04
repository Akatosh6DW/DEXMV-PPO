"""Fit the S19 mapping for the S09 orientation bank or S10 hand alignment."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from s19_pose_retarget import LIMITS, OPTIONS, ROOT
from s19_ranker import fit_binary, score


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def label_bank(path):
    meta = json.loads((path/'complete.json').read_text())
    rows = [json.loads(line) for line in (path/'labels.jsonl').read_text().splitlines()]
    keys = {(r['seed'], r['candidate']) for r in rows}
    candidates = sorted({r['candidate'] for r in rows})
    if len(keys) != len(rows) or len(rows) != meta['labels'] or len(rows) != len(meta['seeds'])*len(candidates):
        raise ValueError(f'Unpaired candidates or missing labels: {path}')
    return meta, rows, candidates


def labels(row):
    cap = row['minimum_successful_tested_cap_rad']
    return [float(row['nominal']), *(float(cap is not None and cap <= bound) for bound in LIMITS)]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--valid', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=731)
    parser.add_argument('--epochs', type=int, default=100)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Use at least one epoch')
    meta, train, candidates = label_bank(args.train)
    other, valid, val_candidates = label_bank(args.valid)
    for field in ('task', 'model_sha256', 'source_sha256', 'limits_rad'):
        if meta.get(field) != other.get(field):
            raise ValueError(f'Training and validation mismatch: {field}')
    if candidates != val_candidates or 0 not in candidates or set(meta['seeds']) & set(other['seeds']):
        raise ValueError('Need disjoint resets and the same complete candidate panel')
    with np.load(args.train/'candidates.npz', allow_pickle=False) as a:
        bank = a['ctrl']
    with np.load(args.valid/'candidates.npz', allow_pickle=False) as a:
        np.testing.assert_array_equal(bank, a['ctrl'])
    if meta['task'] == 'S09':
        with np.load(ROOT/'S09/inputs/reference.npz', allow_pickle=False) as a:
            quats = a['object_quaternion'][:, [1, 2, 3, 0]]
            axes = np.abs(Rotation.from_quat(quats).apply([0., -1., 0.]))
    else:
        axes = np.zeros((1, 3))
    if len(axes) != bank.shape[1]:
        raise ValueError('Source orientation does not match the candidate bank')

    def features(index, candidate):
        delay, thumb, fingers = OPTIONS[candidate]
        return [delay/.25, thumb/.04, fingers/.04, *axes[index]]

    args.output.mkdir(parents=True, exist_ok=False)
    xx = [features(r['source_index'], r['candidate']) for r in train]
    yy = [labels(r) for r in train]
    group = np.stack([np.mean([labels(r) for r in train if r['candidate'] == i], axis=0) for i in candidates])
    fixed = candidates[int(score(group, 'recovery').argmax())]
    methods = {}
    for mode in ('original', 'fixed', 'nominal', 'recovery'):
        if mode in ('fixed', 'original'):
            chosen = np.full(len(axes), 0 if mode == 'original' else fixed)
            training = []
        else:
            net, training = fit_binary(xx, yy, args.seed, args.epochs, mode)
            ranking = torch.tensor([features(i, c) for i in range(len(axes)) for c in candidates], dtype=torch.float32)
            with torch.no_grad():
                p = score(torch.sigmoid(net(ranking)).numpy(), mode).reshape(len(axes), len(candidates))
            chosen = np.asarray(candidates)[p.argmax(axis=1)]
            state = {name: value.detach().numpy() for name, value in net.state_dict().items()}
            np.savez_compressed(args.output/f'{mode}_network.npz', **state)
        path = args.output/f'{mode}_reference.npz'
        np.savez_compressed(path, ctrl=bank[chosen, np.arange(len(axes))], candidate_ids=chosen)
        predicted = np.asarray([labels(r) for r in valid if r['candidate'] == chosen[r['source_index']]])
        if len(predicted) != len(other['seeds']):
            raise ValueError('Validation selection missing an episode')
        validation = dict(count=len(predicted), nominal=int(predicted[:, 0].sum()),
                          recovery=predicted[:, 1:].sum(axis=0).astype(int).tolist())
        methods[mode] = dict(candidate_ids=chosen.tolist(), validation=validation, fit_loss=training,
                             sha256=digest(path))
        print(mode, chosen.tolist(), validation, flush=True)
    (args.output/'fit.json').write_text(json.dumps(dict(task=meta['task'], source_sha256=meta.get('source_sha256'),
        model_sha256=meta.get('model_sha256'), train_labels_sha256=digest(args.train/'labels.jsonl'),
        valid_labels_sha256=digest(args.valid/'labels.jsonl'), methods=methods), indent=2)+'\n')


if __name__ == '__main__':
    main()
