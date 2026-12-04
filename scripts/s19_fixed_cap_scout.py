"""Audit the fixed-base CAP benchmark and probe source-matched retargeting."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT/'artifacts/orca_formal'
TRAINING = FORMAL/'CAP_F01'
TESTING = FORMAL/'CAP_F01_workflow_r1'
GEOMETRY = ROOT/'artifacts/orca_benchmark_suite/S11/P03_contact_fit'
CANDIDATES = ((0., 0.), (.5, 0.), (1., 0.), (1.5, 0.), (1., -.25), (1., .25))


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def audit():
    path = TRAINING/'protocol.json'
    protocol = read(path)
    for filename, expected in protocol['input_sha256'].items():
        if digest(filename) != expected:
            raise ValueError(f'CAP input changed: {filename}')
    for filename, expected in protocol['sources'].items():
        if digest(TRAINING/'sources'/filename) != expected:
            raise ValueError(f'CAP archive source changed: {filename}')
    for recipe in protocol['recipes']:
        run = TRAINING/recipe['label']
        config, proof = (read(run/name) for name in ('run_config.json', 'complete.json'))
        final = run/f"step_{recipe['steps']:09d}/params.pkl"
        if (not proof['complete'] or proof['last']['step'] != recipe['steps']
                or proof['final_params_sha256'] != digest(final)
                or config['protocol_sha256'] != digest(path)
                or not read(run/'formal_audit.json')['passed']):
            raise ValueError(f'Incomplete historical CAP training: {run}')
    scenarios, seeds = protocol['scenarios'], protocol['evaluation_seeds']
    expected = {(r['label'], s, None) for r in protocol['recipes'] for s in scenarios}
    expected.update(('s401_residual', s, base) for s in scenarios for base in ('video', 'initial'))
    results = {}
    for shard in (TESTING/'evaluations_0', TESTING/'evaluations_1'):
        manifest = shard/'manifest.json'
        proof = read(shard/'complete.json')
        items = read(manifest)
        if proof != dict(jobs=len(items['jobs']), manifest_sha256=digest(manifest)):
            raise ValueError(f'Incomplete or altered archive shard: {shard}')
        for job in items['jobs']:
            out = shard/job['label']
            report = read(out/'report.json')
            check = read(out/'independent_audit.json')
            key = job['run'], job['scenario'], job['baseline']
            if (key in results or key not in expected or not check['passed']
                    or report['seeds'] != seeds or report['protocol_sha256'] != digest(path)
                    or report['overrides'] != scenarios[job['scenario']]
                    or report['baseline'] != job['baseline']):
                raise ValueError(f'Historical CAP evaluation does not match the protocol: {out}')
            results[key] = report['metrics']
    if results.keys() != expected:
        raise ValueError('Missing CAP independent panels')
    return protocol, results


def bank(env, correction):
    base = np.asarray(env.reference_ctrl)
    limits = env.mj_model.actuator_ctrlrange.T
    thumb = np.array([env.mj_model.actuator(i).name.startswith('right_t-') for i in range(env.action_size)])
    times = (np.arange(len(base))+1)*env.dt
    ramp = np.clip(times/.75, 0., 1.)
    for gain, lag in CANDIDATES:
        if (gain, lag) == (0., 0.):
            yield base.copy()
            continue
        desired = np.stack([np.interp(times-lag*thumb[i], times, values) for i, values in enumerate(base.T)], axis=1)
        desired = np.clip(desired+ramp[:, None]*gain*correction, *limits)
        previous = np.asarray(env.initial)
        smooth = []
        for row in desired:
            previous = np.clip(row, previous-.1, previous+.1)
            smooth.append(previous)
        yield np.asarray(smooth, dtype=base.dtype)


def scout(protocol, output, ids):
    sys.path.insert(0, str(ROOT/'Aero-Hand/sim_rl/mujoco_playground'))
    from train_oakink_cap import OakInkCap, initialize_cap, make_evaluator, summarize
    from audit_oakink_cap_run import audit_trace
    import jax
    import jax.numpy as jp

    jax.config.update('jax_pmap_shmap_merge', False)
    jax.config.update('jax_default_matmul_precision', 'highest')
    model, reference = Path(protocol['model']), Path(protocol['reference'])
    sources = read(GEOMETRY/'summary.json')['sources']
    if sources[str(model/'model.xml')] != digest(model/'model.xml') or sources[str(reference)] != digest(reference):
        raise ValueError('The contact offset was fitted to a different source')
    env = OakInkCap(model, reference, 'residual', True)
    correction = np.clip(np.asarray(read(GEOMETRY/'fit.json')['ctrl'])-np.asarray(env.initial), -.12, .12)
    references = tuple(bank(env, correction))
    net, params = initialize_cap(env, 401, .7)
    seeds = [28620, 28621]
    output.mkdir(parents=True)
    rows, reset = [], None
    for index in ids:
        env.reference_ctrl = jp.asarray(references[index])
        trace = jax.device_get(make_evaluator(env, net, seeds)(params))
        proof = audit_trace(env, trace)
        report = summarize(trace)
        np.testing.assert_allclose(proof['success'], report['success'], atol=1e-8)
        np.testing.assert_array_equal(trace['requested_residual'], 0.)
        initial = trace['reset_qpos'][:, 0]
        if reset is None:
            reset = initial
        else:
            np.testing.assert_array_equal(reset, initial)
        np.savez_compressed(output/f'candidate_{index}.npz', ctrl=references[index], initial=initial)
        rows.append(dict(candidate=index, gain=CANDIDATES[index][0], thumb_lag_s=CANDIDATES[index][1], **report))
        print(json.dumps(rows[-1]), flush=True)
    (output/'result.json').write_text(json.dumps(dict(
        seeds=seeds, probe_only=True, source_sha256=digest(reference), model_sha256=digest(model/'model.xml'),
        contact_fit_sha256=digest(GEOMETRY/'fit.json'), results=rows), indent=2)+'\n')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--candidates', type=int, choices=range(len(CANDIDATES)), nargs='+',
                        default=[0, 1, 2])
    args = parser.parse_args()
    protocol, endpoints = audit()
    print(f'Verified {len(protocol["recipes"])} training jobs, {len(endpoints)} independent panels, '
          f'{len(endpoints)*len(protocol["evaluation_seeds"])} cases', flush=True)
    if args.output:
        scout(protocol, args.output, args.candidates)


if __name__ == '__main__':
    main()
