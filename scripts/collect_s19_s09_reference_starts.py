"""Rebuild the S09 training reset bank with the frozen R1 retargeting change."""

from argparse import ArgumentParser
from pathlib import Path
import sys
from unittest.mock import patch

import jax.numpy as jp
import numpy as np

import collect_s09_reference_starts as historical
from run_s19_guidance_history import digest, read
from s19_ppo_resume import instrument


SUITE = historical.runner.ROOT/'artifacts/orca_benchmark_suite'
OUTPUT = SUITE/'S19/S09/reference_starts'
FIT = SUITE/'S19/S09/map_R1/fit.json'


def load_delta(fit_path, mode):
    fit = read(fit_path)
    model = SUITE/'S09/inputs/model.xml'
    source = model.with_name('reference.npz')
    if fit['task'] != 'S09' or fit['source_sha256'] != digest(source) or fit['model_sha256'] != digest(model):
        raise ValueError('The fitted R1 reference does not match the original S09 scene')
    bank = {}
    for name in ('original', mode):
        if name in bank:
            continue
        path = fit_path.with_name(f'{name}_reference.npz')
        if digest(path) != fit['methods'][name]['sha256']:
            raise ValueError(f'Changed S09 mapping bank at {path}')
        with np.load(path, allow_pickle=False) as saved:
            bank[name] = saved['ctrl']
    env = historical.runner.OrcaS09Grasp(model, 'residual', source)
    np.testing.assert_array_equal(env.reference_ctrl, bank['original'])
    if bank[mode].shape != bank['original'].shape or not np.isfinite(bank[mode]).all():
        raise ValueError('R1 does not retain the six orientation banks and 17 joint targets')
    delta = bank[mode]-bank['original']
    metadata = dict(mode=mode, fit_sha256=digest(fit_path), wrapper_sha256=digest(Path(__file__)),
                    bank_sha256=fit['methods'][mode]['sha256'], original_bank_sha256=fit['methods']['original']['sha256'],
                    control_change='Mapped reference minus original reference, added to each original demonstration control',
                    original_development_and_test_resets=False)
    return jp.asarray(delta), metadata


def add_delta(env, initial, actions, delta):
    correction = delta[initial.info['reference_index'], :len(actions)]
    original = env._lowers + (actions+1)*.5*(env._uppers-env._lowers)
    requested = original + correction
    mapped = jp.where(correction != 0, env.ctrl_to_action(requested), actions)
    clipped = (requested < env._lowers) | (requested > env._uppers)
    return mapped, jp.sum(clipped & (correction != 0)), jp.max(jp.abs(correction))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('original','recovery'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(OUTPUT):
        parser.error(f'Write reset states under {OUTPUT}')
    delta, mapping = load_delta(FIT, args.mode)
    collect, _ = instrument(historical.main, (
        ('    allowed = runner.ROOT/"artifacts/orca_benchmark_suite/S09/bc_repair/ppo_improvement_20261018"',
         '    allowed = destination'),
        ('        initial = env.reset(jax.random.PRNGKey(seed))\n',
         '        initial = env.reset(jax.random.PRNGKey(seed))\n'
         '        actions, clipped, largest = add_delta(env, initial, actions, mapping_delta)\n'),
        ('        return initial, selected, desired, ever_done[jp.asarray(FRAMES)-1]\n',
         '        return initial, selected, desired, ever_done[jp.asarray(FRAMES)-1], clipped, largest\n'),
        ('    (args.output/"protocol.json").write_text',
         '    protocol["s19_mapping"] = mapping\n'
         '    (args.output/"protocol.json").write_text'),
        ('    for seed, commands in zip(seeds,actions):\n'
         '        initial, selected, desired, ever_done = jax.device_get(collect(jp.int32(seed),jp.asarray(commands)))',
         '    control_changes = []\n'
         '    for seed, commands in zip(seeds,actions):\n'
         '        initial, selected, desired, ever_done, clipped, largest = jax.device_get(collect(jp.int32(seed),jp.asarray(commands)))\n'
         '        control_changes.append(dict(seed=int(seed), clipped_targets=int(clipped), max_requested_delta_rad=float(largest)))'),
        ('        max_qpos_error=max_q,max_qvel_error=max_v,policy_updates=0)',
         '        max_qpos_error=max_q,max_qvel_error=max_v,policy_updates=0,control_changes=control_changes)'),
    ), destination=OUTPUT, add_delta=add_delta, mapping_delta=delta, mapping=mapping)
    arguments = ['--output', str(args.output)]
    if args.smoke:
        arguments.append('--smoke')
    with patch.object(sys,'argv',[sys.argv[0],*arguments]):
        collect()


if __name__ == '__main__':
    main()
