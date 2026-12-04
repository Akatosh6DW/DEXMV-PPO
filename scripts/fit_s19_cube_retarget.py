"""Learn cube reference ranking from paired nominal and recovery replay labels."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from shutil import copyfile
import time

import numpy as np


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_bank(paths):
    bank = []
    for path in paths:
        rows = [json.loads(line) for line in (path / 'labels.jsonl').read_text().splitlines()]
        expected = json.loads((path / 'complete.json').read_text())['labels']
        if not expected or len(rows) != expected:
            raise ValueError(f'Incomplete label bank {path}')
        bank.extend(rows)
    keys = [(r['benchmark'], r['seed'], r['candidate'], r['force_n']) for r in bank]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate paired labels')
    return bank


def features(context, candidate, force):
    delay, thumb, opposition = candidate
    return [delay/.25, thumb/.04, opposition/.04, context['jitter']/.006,
            context.get('yaw_degrees', 0.)/10., context.get('friction_scale', 1.),
            context.get('mass_scale', 1.)/2., force/1.2]


def target(row, caps):
    cap = row['minimum_successful_tested_cap_rad']
    return [float(row['nominal']), *(float(cap is not None and cap <= bound) for bound in caps)]


def fit(rows, seed, epochs, mode, candidates, caps, benchmarks):
    from s19_ranker import fit_binary

    inputs = [features(benchmarks[row['benchmark']], candidates[row['candidate']], row['force_n']) for row in rows]
    return fit_binary(inputs, [target(row, caps) for row in rows], seed, epochs, mode)


def rank(net, mode, context, forces, candidates):
    import torch

    from s19_ranker import score

    x = torch.tensor([features(context, candidate, force) for candidate in candidates for force in forces])
    with torch.no_grad():
        prediction = torch.sigmoid(net(x)).numpy().reshape(len(candidates), len(forces), -1)
    return score(prediction.mean(axis=1), mode)


def on_labels(rows, chosen, caps):
    selected = np.asarray([target(row, caps) for row in rows if row['candidate'] == chosen])
    return dict(n=len(selected), nominal=float(selected[:, 0].mean()),
                recoverable_by_cap=selected[:, 1:].mean(axis=0).tolist())


def write_reference(path, env, packet, trajectory):
    from orca_residual_controls import load_reference

    controls = np.vstack((packet['ctrl'][0], trajectory))
    np.savez_compressed(path, **dict(packet, ctrl=controls, time=np.arange(len(controls))*env.dt))
    reloaded, _ = load_reference(path, env._lowers, env._uppers, env._config.initial_ctrl,
                                 env.dt, len(trajectory), env._config.max_ctrl_delta)
    np.testing.assert_allclose(reloaded, trajectory, rtol=0, atol=2e-7)
    return sha256(path)


def label_inputs(args):
    model_hash, reference_hash = sha256(args.model), sha256(args.reference)
    for path in (*args.train, *args.valid):
        protocol = json.loads((path / 'protocol.json').read_text())
        if (protocol.get('task', 'cube') != args.task or protocol['model_sha256'] != model_hash
                or protocol['reference_sha256'] != reference_hash):
            raise ValueError(f'Label bank does not match this historical scene and reference: {path}')
    train_rows, valid_rows = read_bank(args.train), read_bank(args.valid)
    if {row['seed'] for row in train_rows} & {row['seed'] for row in valid_rows}:
        raise ValueError('Fitting and validation reset seeds must be disjoint')
    inputs = dict(training_rows=len(train_rows), validation_rows=len(valid_rows),
                  forces_n=sorted({row['force_n'] for row in train_rows}), seed=args.seed, epochs=args.epochs,
                  train_label_sha256={str(path): sha256(path/'labels.jsonl') for path in args.train},
                  validation_label_sha256={str(path): sha256(path/'labels.jsonl') for path in args.valid},
                  task=args.task, model_sha256=model_hash, source_sha256=reference_hash,
                  fitter_sha256=sha256(Path(__file__)))
    return inputs, train_rows, valid_rows


def prepare_reference_bank(args, inputs):
    from s19_cube_retarget import CAPS, CANDIDATES, candidate_references
    from orca_suite_env import BENCHMARKS
    from s19_fixed_tasks import fixed_env

    args.output.mkdir(parents=True, exist_ok=False)
    env = fixed_env(args.task, args.model, 'residual', args.reference, 'B0_nominal')
    refs, _, packet = candidate_references(env, args.reference, early_cube=args.task == 'early_cube')
    hashes = {
        candidate: write_reference(args.output / f'candidate_{candidate}_reference.npz', env, packet, trajectory)
        for candidate, trajectory in enumerate(refs)
    }
    bank = dict(inputs=inputs, caps_rad=CAPS, candidates=CANDIDATES, benchmarks=BENCHMARKS,
                candidates_sha256=hashes)
    staging = args.output/'reference_bank.tmp'
    staging.write_text(json.dumps(bank, indent=2)+'\n')
    staging.replace(args.output/'reference_bank.json')


def fit_reference_bank(args, inputs, train_rows, valid_rows, started):
    from s19_ranker import score

    bank = json.loads((args.output/'reference_bank.json').read_text())
    if bank['inputs'] != inputs:
        raise ValueError('Prepared references use different fit inputs')
    candidates, caps, benchmarks = (bank[name] for name in ('candidates', 'caps_rad', 'benchmarks'))
    hashes = {str(candidate): sha256(args.output/f'candidate_{candidate}_reference.npz')
              for candidate in range(len(candidates))}
    if hashes != bank['candidates_sha256']:
        raise ValueError('Prepared reference hashes changed before fitting')
    by_candidate = np.asarray([np.mean([target(row, caps) for row in train_rows if row['candidate'] == c], axis=0)
                               for c in range(len(candidates))])
    if not np.isfinite(by_candidate).all():
        raise ValueError('Each candidate needs training labels')
    fixed = int(np.argmax(score(by_candidate, 'recovery')))
    result = dict(inputs, caps_rad=caps, candidates=candidates, candidates_sha256=hashes, methods={})
    ranked = {mode: fit(train_rows, args.seed, args.epochs, mode, candidates, caps, benchmarks)
              for mode in ('nominal', 'recovery')}
    for mode in ('original', 'fixed', 'nominal', 'recovery'):
        if mode in ranked:
            net, losses = ranked[mode]
            scores = {benchmark: rank(net, mode, context, inputs['forces_n'], candidates).tolist()
                      for benchmark, context in benchmarks.items()}
            chosen = {benchmark: int(np.argmax(values)) for benchmark, values in scores.items()}
            state = {name: value.detach().cpu().numpy() for name, value in net.state_dict().items()}
            np.savez_compressed(args.output / f'{mode}_network.npz', **state)
        else:
            chosen = dict.fromkeys(benchmarks, 0 if mode == 'original' else fixed)
            losses, scores = [], {}
        candidate = chosen['B0_nominal']
        path = args.output / f'{mode}_reference.npz'
        copyfile(args.output/f'candidate_{candidate}_reference.npz', path)
        ref_hash = sha256(path)
        validation = {}
        for benchmark in sorted({r['benchmark'] for r in valid_rows}):
            rows = [r for r in valid_rows if r['benchmark'] == benchmark]
            validation[benchmark] = on_labels(rows, chosen[benchmark], caps)
        result['methods'][mode] = dict(candidate=candidate, by_condition=chosen, scores=scores,
                                        fit_loss=losses, validation=validation, ref_sha256=ref_hash)
        print(mode, 'candidate', candidate, 'validation', validation, flush=True)
    result['elapsed_sec'] = time.monotonic()-started
    staging = args.output/'fit.tmp'
    staging.write_text(json.dumps(result, indent=2)+'\n')
    staging.replace(args.output/'fit.json')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, nargs='+', required=True)
    parser.add_argument('--valid', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', default='cube')
    parser.add_argument('--model', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seed', type=int, default=731)
    parser.add_argument('--phase', choices=('full', 'geometry', 'rank'), default='full')
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error('Need positive fit epochs')
    if args.phase == 'rank' and (args.model is None or args.reference is None):
        parser.error('Ranking prepared references requires the original model and reference paths')
    if args.phase != 'rank':
        from s19_cube_retarget import MODEL, REFERENCE
        from s19_fixed_tasks import TASKS

        if args.task not in TASKS:
            parser.error(f'Unknown task {args.task}')
        args.model = args.model or MODEL
        args.reference = args.reference or REFERENCE
    started = time.monotonic()
    inputs, train_rows, valid_rows = label_inputs(args)
    if args.phase != 'rank':
        prepare_reference_bank(args, inputs)
    if args.phase != 'geometry':
        fit_reference_bank(args, inputs, train_rows, valid_rows, started)


if __name__ == '__main__':
    main()
