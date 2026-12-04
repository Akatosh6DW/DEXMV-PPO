"""Compare video references at zero PPO updates on the original E01 initial states."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from run_s19_guidance_history import GUIDANCE, SOURCE, digest, read, save
from s19_guidance_scoring import TRACE_FIELDS, check_trace


def evaluate(arm, reference, seeds, root):
    import jax
    import jax.numpy as jp
    from orca_guidance_recheck import RewardAblationGrasp, make_evaluator, score
    from train_orca_residual import initialize_zero_mean

    dest = root/arm
    dest.mkdir(exist_ok=True)
    recipe = dict(seeds=seeds, reference_sha256=digest(reference), weight_seed=10,
                  initial_std=.7, online_ppo_steps=0, backend=jax.default_backend(),
                  evaluator_sha256=digest(Path(__file__)))
    save(dest/'protocol.json', recipe, freeze=True)
    net, params = initialize_zero_mean(10, .7)
    env = RewardAblationGrasp('residual', 'shaped', reference)
    run = make_evaluator(env, net, None, include_initial=True)
    panels = []
    for index in range(0, len(seeds), 8):
        panel = seeds[index:index+8]
        folder = dest/str(panel[0])
        folder.mkdir(exist_ok=True)
        result = folder/'episodes.json'
        if not result.is_file():
            keys = jax.vmap(jax.random.PRNGKey)(jp.asarray(panel, jp.int32))
            trace = jax.device_get(run(params, keys))
            if not all(np.isfinite(arr).all() for arr in trace.values()):
                raise FloatingPointError(f'Nonfinite prior replay: {folder}')
            _, holds, successes = score(trace, env)
            if trace['requested_residual'].any():
                raise ValueError('Zero-update policy generated a nonzero correction')
            temporary = folder/'traces.tmp.npz'
            np.savez_compressed(temporary, **{key: trace[key] for key in TRACE_FIELDS})
            temporary.replace(folder/'traces.npz')
            save(result, dict(seeds=panel, hold_sec=holds.tolist(), success30=successes.tolist()))
        evidence = read(result)
        if evidence['seeds'] != panel:
            raise ValueError(f'Independent initial state list changed at {folder}')
        with np.load(folder/'traces.npz', allow_pickle=False) as trace:
            check_trace(trace, evidence)
            evidence['initial_qpos'] = trace['initial_qpos']
        panels.append(evidence)
        print(arm, panel[0], sum(evidence['success30']), len(panel), flush=True)
    return panels


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    fit = read(args.fit/'fit.json')
    reference = args.fit/'recovery_reference.npz'
    if (fit['task'] != 'early_cube' or fit['source_sha256'] != digest(SOURCE)
            or fit['methods']['recovery']['ref_sha256'] != digest(reference)):
        raise ValueError('The learned reference does not belong to the historical E01 scene')
    panel = GUIDANCE/'E01_heldout/protocol.json'
    seeds = read(panel)['seeds']
    args.output.mkdir(parents=True, exist_ok=True)
    old = evaluate('original', SOURCE, seeds, args.output)
    import jax
    jax.clear_caches()
    new = evaluate('recovery', reference, seeds, args.output)
    by_arm = {'original': [], 'recovery': []}
    holds = {'original': [], 'recovery': []}
    for a, b in zip(old, new, strict=True):
        np.testing.assert_array_equal(a['initial_qpos'], b['initial_qpos'])
        for arm, case in (('original', a), ('recovery', b)):
            by_arm[arm].extend(case['success30'])
            holds[arm].extend(case['hold_sec'])
    original, recovery = (np.asarray(by_arm[arm]) for arm in ('original', 'recovery'))
    record = dict(online_ppo_steps=0, seeds=seeds, heldout_protocol_sha256=digest(panel),
                  matched_qpos=True, successes={k: sum(v) for k, v in by_arm.items()},
                  recovery_only=int((recovery & ~original).sum()),
                  original_only=int((original & ~recovery).sum()), success30=by_arm, hold_sec=holds)
    save(args.output/'comparison.json', record)
    print(record['successes'], flush=True)


if __name__ == '__main__':
    main()
