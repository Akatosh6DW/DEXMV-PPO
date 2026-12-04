"""Replay the same CAP checkpoint while withholding early residual actions."""

from argparse import ArgumentParser
from pathlib import Path
import pickle
import sys

import numpy as np

from run_s19_fixed_cap import SUITE, factory, write
from s19_fixed_cap_scout import ROOT, audit, digest, read


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=SUITE/'residual_onset_diagnostic.json')
    args = p.parse_args()
    sys.path.insert(0, str(ROOT/'Aero-Hand/sim_rl/mujoco_playground'))

    import jax
    import jax.numpy as jp
    from audit_oakink_cap_run import audit_trace
    from s19_ppo_resume import instrument
    from train_oakink_cap import OakInkCap, initialize_cap, make_evaluator, summarize

    jax.config.update('jax_pmap_shmap_merge', False)
    jax.config.update('jax_default_matmul_precision', 'highest')
    protocol, _ = audit()
    reference = SUITE/'map_R1/recovery_reference.npz'
    env = factory(OakInkCap, reference)(protocol['model'], protocol['reference'], 'residual', True)
    net, _ = initialize_cap(env, 401, .7)
    checkpoint = SUITE/'training/smoke_R1_s401/step_000008192/params.pkl'
    config = read(checkpoint.parent.parent/'run_config.json')
    source = SUITE.parent/'CAP_F01_map_scout/candidate_5.npz'
    if config['s19']['mapping']['reference_sha256'] != digest(source):
        raise ValueError('The development policy used a different mapping')
    with np.load(source, allow_pickle=False) as a:
        np.testing.assert_array_equal(a['ctrl'], np.asarray(env.reference_ctrl))
    params = pickle.loads(checkpoint.read_bytes())
    seeds = [28664, 28665]
    metrics, expected = [], None
    for onset in (0, 20, 40, 60, 400):
        evaluator, _ = instrument(make_evaluator, (
            ('                nxt = env.step(state, action)',
             '                action = jp.where(state.info["step"] < onset, jp.zeros_like(action), action)\n'
             '                nxt = env.step(state, action)'),
        ), onset=onset, jp=jp)
        trace = jax.device_get(evaluator(env, net, seeds)(params))
        proof = audit_trace(env, trace)
        reset = trace['reset_qpos'][:, 0]
        if expected is not None:
            np.testing.assert_array_equal(reset, expected)
        else:
            expected = reset
        np.testing.assert_array_equal(trace['requested_residual'][:, :onset], 0.)
        row = dict(first_residual_step=onset, first_residual_sec=onset*env.dt,
                   episodes=proof['episodes'], **summarize(trace))
        metrics.append(row)
        print(row, flush=True)
    write(args.output, dict(seeds=seeds, diagnostics_only=True, checkpoint_sha256=digest(checkpoint),
         reference_sha256=digest(reference), initial_qpos=expected.tolist(), results=metrics))


if __name__ == '__main__':
    main()
