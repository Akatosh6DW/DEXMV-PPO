"""Fit recovery-aware CAP timing using only predeclared development resets."""

from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import numpy as np

from s19_fixed_cap_scout import CANDIDATES, ROOT, audit, digest, read


SUITE = ROOT/'artifacts/orca_benchmark_suite/S19/CAP_F01'
TRAINS = tuple(range(28640, 28648))
VALIDS = tuple(range(28660, 28664))
HOLDS = (0, 2, 5)
HOLD_START = 54


def pause(reference, initial, length):
    if length == 0:
        return reference
    ticks = np.arange(len(reference))
    ticks[HOLD_START:] = np.maximum(HOLD_START-1, ticks[HOLD_START:]-length)
    result = reference[ticks]
    np.testing.assert_array_less(np.abs(np.diff(np.vstack((initial, result)), axis=0)), .100001)
    return result


def collect(env, references, seeds, labels, output):
    import jax
    import jax.numpy as jp
    from audit_oakink_cap_run import audit_trace
    from train_oakink_cap import initialize_cap, make_evaluator

    net, params = initialize_cap(env, 401, .7)
    shared_reset = None
    for index, reference in enumerate(references):
        for length in HOLDS:
            path = output/f'c{index}_hold{length}.json'
            if path.exists():
                rows = read(path)
            else:
                env.reference_ctrl = jp.asarray(pause(reference, np.asarray(env.initial), length))
                trace = jax.device_get(make_evaluator(env, net, seeds)(params))
                proof = audit_trace(env, trace)
                initial = trace['reset_qpos'][:, 0].copy()
                if shared_reset is None:
                    shared_reset = initial
                else:
                    np.testing.assert_array_equal(initial, shared_reset)
                active, alive = trace['active'], trace['alive']
                peak = np.max(np.where(active, trace['degrees'], -np.inf), axis=1)
                finished = trace['degrees'][:, -1]
                acceptable = alive[:, -1] & ~np.any((trace['forbidden'] > 0) & active, axis=1)
                acceptable &= np.max(np.where(active, trace['hand_penetration'], 0.), axis=1) <= .005
                turn = acceptable & (finished >= 180.) & (finished >= .65*peak)
                rows = [dict(seed=seed, candidate=index, hold_steps=length, strict=proof['episodes']['success'][i],
                             released=proof['episodes']['released'][i], turned_phase=bool(turn[i]),
                             peak_deg=float(peak[i]), final_deg=float(finished[i]),
                             controls=int(active[i].sum())) for i, seed in enumerate(seeds)]
                temporary = path.with_suffix('.tmp')
                temporary.write_text(json.dumps(rows, indent=2)+'\n')
                temporary.replace(path)
                jax.clear_caches()
            if [(r['seed'], r['candidate'], r['hold_steps']) for r in rows] != [
                    (s, index, length) for s in seeds]:
                raise ValueError(f'CAP label block uses different controls or development seeds: {path}')
            labels.extend(rows)
        print('CAP labels', index, len(labels), flush=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=SUITE/'map_R1')
    args = p.parse_args()
    sys.path.insert(0, str(ROOT/'Aero-Hand/sim_rl/mujoco_playground'))
    import jax
    import torch
    from s19_fixed_cap_scout import GEOMETRY, bank
    from s19_ranker import fit_binary, score
    from train_oakink_cap import OakInkCap

    jax.config.update('jax_pmap_shmap_merge', False)
    jax.config.update('jax_default_matmul_precision', 'highest')
    protocol, _ = audit()
    seeds = list((*TRAINS, *VALIDS))
    if set(seeds) & (set(protocol['evaluation_seeds']) | set(protocol['monitoring_seeds'])):
        raise ValueError('CAP development labels overlap a frozen scoring population')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    model, reference = Path(protocol['model']), Path(protocol['reference'])
    sources = read(GEOMETRY/'summary.json')['sources']
    if sources[str(model/'model.xml')] != digest(model/'model.xml') or sources[str(reference)] != digest(reference):
        raise ValueError('The CAP contact calibration used different inputs')
    spec = dict(source_sha256=digest(reference), model_sha256=digest(model/'model.xml'),
                grip_fit_sha256=digest(GEOMETRY/'fit.json'), candidates=list(map(list, CANDIDATES)),
                train_seeds=list(TRAINS), validation_seeds=list(VALIDS), hold_steps=list(HOLDS),
                hold_start=HOLD_START, phase_end_angle_deg=180., phase_min_retained_fraction=.65)
    lock = output/'label_protocol.json'
    if lock.exists() and read(lock) != spec:
        raise ValueError('CAP label protocol changed')
    if not lock.exists():
        lock.write_text(json.dumps(spec, indent=2)+'\n')
    env = OakInkCap(model, reference, 'residual', True)
    correction = np.clip(np.asarray(read(GEOMETRY/'fit.json')['ctrl'])-np.asarray(env.initial), -.12, .12)
    references = tuple(bank(env, correction))
    labels = []
    collect(env, references, seeds, labels, output)
    lookup = {(r['candidate'], r['seed'], r['hold_steps']): r['turned_phase'] for r in labels}
    x = [[scale, lag/.25] for scale, lag in CANDIDATES]
    y = [[lookup[index, seed, minutes] for minutes in HOLDS]
         for index in range(len(x)) for seed in TRAINS]
    methods = {}
    for mode in ('nominal', 'recovery'):
        net, loss = fit_binary([features for features in x for _ in TRAINS], y, 731, 100, mode)
        with torch.no_grad():
            probability = torch.sigmoid(net(torch.tensor(x, dtype=torch.float32))).numpy()
        selected = int(score(probability, mode).argmax())
        path = output/f'{mode}_reference.npz'
        np.savez_compressed(path, ctrl=references[selected], candidate=selected)
        np.savez_compressed(output/f'{mode}_network.npz',
                            **{key: val.numpy() for key, val in net.state_dict().items()})
        methods[mode] = dict(candidate=selected, reference_sha256=digest(path), loss=loss,
                             validation_counts=[sum(lookup[selected, seed, hold] for seed in VALIDS) for hold in HOLDS])
    (output/'fit.json').write_text(json.dumps(dict(spec, methods=methods, labels=len(labels),
        train_controls=sum(r['controls'] for r in labels if r['seed'] in TRAINS),
        validation_controls=sum(r['controls'] for r in labels if r['seed'] in VALIDS)), indent=2)+'\n')
    print(json.dumps(methods), flush=True)


if __name__ == '__main__':
    main()
