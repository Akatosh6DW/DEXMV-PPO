"""Repeat S09 E91–E93 with original and recovery-mapped reset-state banks."""

from argparse import ArgumentParser
import math
from pathlib import Path
import sys
from time import time_ns
from unittest.mock import patch

import jax
import jax.numpy as jp
import numpy as np

from collect_s19_s09_reference_starts import FIT, OUTPUT, SUITE
from report_s19_pose import verify_episodes
import run_s09_ppo_improvement as improvement
import run_s09_reference_starts as historical
from report_s19_cube import paired
from run_s19_guidance_history import digest, read, save
from s19_ppo_resume import instrument


HISTORY = SUITE/'S09/bc_repair/ppo_improvement_20261018'
VARIANTS = {'open': ('E91_bc_reference_starts_control','original',0.),
            'original_uniform': ('E92_bc_reference_starts_mix','original',.5),
            'original_balanced': ('E93_bc_balanced_reference_starts','original',.5),
            'recovery_uniform': ('E92_bc_reference_starts_mix','recovery',.5),
            'recovery_balanced': ('E93_bc_balanced_reference_starts','recovery',.5)}
STEPS = (0,40960)
PRE_BALANCING_FIX = '3ab292f89e0f4c3713147145a3fee81837ecf45886f6731ea2a413a8ff0643fb'


def balanced_lookup(modes):
    if modes.ndim != 1 or not len(modes) or not np.isin(modes, np.arange(6)).all():
        raise ValueError('Expected a vector of S09 reference modes')
    classes = [np.flatnonzero(modes == mode).astype(np.int32) for mode in range(6)]
    counts = np.asarray([len(group) for group in classes], dtype=np.int32)
    present = [group for group in classes if len(group)]
    per_class = math.lcm(*(len(group) for group in present))
    lookup = np.stack([np.pad(group, (0,int(counts.max())-len(group))) for group in present])
    return counts, lookup, per_class


class BalancedReferenceStarts(historical.ReferenceStarts):
    def __init__(self, env, bank, probability):
        super().__init__(env,bank,probability)
        self.class_counts, lookup, self.per_class = balanced_lookup(np.asarray(bank.info['reference_index']))
        self.lookup = jp.asarray(lookup)
        self.present_counts = jp.asarray(self.class_counts[self.class_counts>0])
        self.virtual_states = self.per_class*len(lookup)

    def physical_index(self, key):
        index = jax.random.randint(key,(),0,self.virtual_states)
        mode, slot = divmod(index,self.per_class)
        return self.lookup[mode,slot % self.present_counts[mode]]

    reset, _ = instrument(historical.ReferenceStarts.reset, (
        ('    index = jax.random.randint(choice,(),0,self.count)', '    index = self.physical_index(choice)'),
    ))


def paired_cases(episodes, seeds):
    verify_episodes(episodes,seeds)
    return {row['seed']:int(row['success30']) for row in episodes}


def fitted_bank(mode):
    path = OUTPUT/mode
    meta = read(path/'manifest.json')
    oracle = read(HISTORY/'reference_starts_train_20261021/manifest.json')
    invariant = ('seeds','frames','source_training_split','model_sha256','source_manifest_sha256',
                 'source_dataset_sha256','reference_sha256','collection_interactions','native_validation_interactions')
    if (any(meta[key] != oracle[key] for key in invariant) or meta['status'] != 'completed'
            or meta['s19_mapping']['mode'] != mode or meta['s19_mapping']['fit_sha256'] != digest(FIT)
            or meta['state_sha256'] != digest(path/'states.pkl') or meta['validation_or_test_used']):
        raise ValueError(f'Cannot bind the matched S09 reference state bank at {path}')
    if mode == 'original' and {(r['seed'], r['frame'], r['accepted']) for r in meta['records']} != {
            (r['seed'], r['frame'], r['accepted']) for r in oracle['records']}:
        raise ValueError('Original-actions replay changed the archived physical eligibility decisions')
    return path, meta


def recipe(variant):
    name, mode, probability = VARIANTS[variant]
    old = HISTORY/name
    config = read(old/'run_config.json')
    control = read(old/'constraint_config.json')
    reset = read(old/'reference_reset_config.json')
    parent = Path(config['checkpoint'])
    if (config['steps'] != STEPS[-1] or config['evals'] != 2 or config['method'] != 'guided'
            or config['orientation'] != 'uniform' or digest(parent) != config['checkpoint_sha256']
            or probability != reset['reset_probability'] or control['teacher_kl_weight'] != 0):
        raise ValueError(f'Archived policy, curriculum or PPO recipe changed: {old}')
    options = ['--input', config['input'], '--checkpoint', str(parent), '--method', config['method'], '--allow-cpu',
               '--critic-lr', str(control['critic_learning_rate'])]
    for key in ('steps','evals','eval_start','eval_count','eval_batch','seed','std','learning_rate',
                'orientation','approach_weight','coverage_weight'):
        options.extend(('--'+key.replace('_','-'), str(config[key])))
    return config, options, mode, probability


def balanced_config(counts):
    virtual_states = math.lcm(*(value for value in counts if value))*sum(value > 0 for value in counts)
    return dict(counts=list(counts), reference_draws=virtual_states, same_index_distribution_as_archived=True)


def run_binding(variant, config, bank, meta):
    return dict(variant=variant, history_cfg=config, population_sha256=digest(bank/'manifest.json'),
                mapping=meta['s19_mapping'], wrapper_sha256=digest(Path(__file__)), backend='cpu')


def unbalanced_legacy_run(variant, output):
    return (variant.endswith('_balanced') and (output/'s19_protocol.json').is_file()
            and read(output/'s19_protocol.json')['wrapper_sha256'] == PRE_BALANCING_FIX
            and not (output/'balanced_reset_config.json').is_file())


def verify_run(variant, output, config, bank, meta, probability):
    expected = run_binding(variant, config, bank, meta)
    binding = read(output/'s19_protocol.json')
    if not variant.endswith('_balanced') and binding['wrapper_sha256'] == PRE_BALANCING_FIX:
        expected['wrapper_sha256'] = PRE_BALANCING_FIX
    summary = read(output/'summary.json')
    reset = read(output/'reference_reset_config.json')
    if (binding != expected or summary['status'] != 'completed' or summary['final_step'] != STEPS[-1]
            or reset['reset_probability'] != probability or reset['reset_bank'] != str(bank.resolve())
            or reset['reset_bank_sha256'] != meta['state_sha256']
            or reset['bank_manifest_sha256'] != expected['population_sha256']
            or not reset['training_only'] or reset['eval_environment_wrapped']
            or reset['teacher_hold_credit_inherited'] or reset['absolute_horizon_steps'] != 800):
        raise ValueError(f'Incomplete or unverified S09 PPO run at {output}')
    if variant.endswith('_balanced') and read(output/'balanced_reset_config.json') != balanced_config(meta['pose_counts']):
        raise ValueError(f'Class-balanced reset distribution was not used at {output}')
    for step in STEPS:
        if not (output/f'step_{step:09d}/params.pkl').is_file():
            raise ValueError(f'Missing S09 checkpoint at {output}, step {step}')


def reference_starts_entry(wrapper):
    entry, _ = instrument(historical.main, (
        ('    allowed = constrained.improvement.runner.ROOT/"artifacts/orca_benchmark_suite/S09/bc_repair/ppo_improvement_20261018"',
         '    allowed = run_root'),
    ), run_root=OUTPUT, ReferenceStarts=wrapper)
    return entry


def train(variant):
    output = OUTPUT/'runs'/variant
    cfg, options, mode, probability = recipe(variant)
    bank, meta = fitted_bank(mode)
    if unbalanced_legacy_run(variant, output):
        suffix = f'.unbalanced.{time_ns()}'
        heldout = OUTPUT/'heldout'/variant
        if heldout.exists():
            heldout.rename(heldout.with_name(variant+suffix))
        output.rename(output.with_name(output.name+suffix))
    summary = output/'summary.json'
    if not summary.is_file():
        if output.exists():
            output.rename(output.with_name(f'{output.name}.interrupted.{time_ns()}'))
        improve, _ = instrument(improvement.main, (
            ('    root = runner.ROOT/"artifacts/orca_benchmark_suite/S09/bc_repair/ppo_improvement_20261018"',
             '    root = run_root'),
        ), run_root=OUTPUT)
        reference_starts = historical.ReferenceStarts

        def wrap(env, states, chance):
            if variant.endswith('_balanced'):
                wrapped = BalancedReferenceStarts(env,states,chance)
                metadata = balanced_config(wrapped.class_counts.tolist())
                if metadata != balanced_config(meta['pose_counts']) or metadata['reference_draws'] != wrapped.virtual_states:
                    raise ValueError('Balanced reset probabilities disagree with the fitted bank')
                save(output/'balanced_reset_config.json',metadata)
                return wrapped
            return reference_starts(env,states,chance)

        start = reference_starts_entry(wrap)
        arguments = ['--output',str(output),'--reset-bank',str(bank),'--reference-reset-probability',str(probability),*options]
        with patch.object(improvement,'main',improve), patch.object(sys,'argv',[sys.argv[0],*arguments]):
            start()
        save(output/'s19_protocol.json',run_binding(variant,cfg,bank,meta),freeze=True)
    verify_run(variant,output,cfg,bank,meta,probability)
    return output


def evaluate(run, checkpoint_step, start, count, opts):
    weights = run/f'step_{checkpoint_step:09d}/params.pkl'
    output = OUTPUT/'heldout'/run.name/f'step_{checkpoint_step:09d}'
    if not (output/'summary.json').is_file():
        if output.exists():
            output.rename(output.with_name(f'{output.name}.interrupted.{time_ns()}'))
        improve, _ = instrument(improvement.main, (
            ('    root = runner.ROOT/"artifacts/orca_benchmark_suite/S09/bc_repair/ppo_improvement_20261018"',
             '    root = run_root'),
        ), run_root=OUTPUT)
        options = list(opts)
        overrides = {'--steps':0, '--evals':1, '--eval-start':start, '--eval-count':count, '--checkpoint':weights}
        for name,value in overrides.items():
            options[options.index(name)+1] = str(value)
        index = options.index('--critic-lr')
        del options[index:index+2]
        with patch.object(sys,'argv',[sys.argv[0],'--output',str(output),*options]):
            improve()
    return verified_replay(output, weights, start, count, freeze_initial=True)


def verified_replay(output, weights, start, count, freeze_initial=False):
    config = read(output/'run_config.json')
    if (config['checkpoint_sha256'] != digest(weights) or config['steps'] or config['eval_start'] != start
            or config['eval_count'] != count or config['backend'] != 'cpu' or config['orientation'] != 'uniform'):
        raise ValueError(f'Mismatched independent S09 replay at {output}')
    panel = output/'step_000000000'
    with np.load(panel/'initial_states.npz',allow_pickle=False) as states:
        seeds = list(range(start,start+count))
        np.testing.assert_array_equal(states['seeds'],seeds)
        initial = OUTPUT/'heldout/initial_qpos.json'
        qpos = states['qpos'].tolist()
        if freeze_initial:
            save(initial,qpos,freeze=True)
        elif qpos != read(initial):
            raise ValueError(f'Independent open-hand initial states changed at {output}')
    return paired_cases(read(panel/'episodes.json'),seeds)


def report(allow_partial=False):
    panels, provenance, invalidated = {}, {}, []
    start, count = read(SUITE/'S09/protocol.json')['test_strata']['uniform']
    for variant in VARIANTS:
        run = OUTPUT/'runs'/variant
        if unbalanced_legacy_run(variant, run):
            invalidated.append(variant)
            continue
        if not (run/'paired_panel.json').is_file():
            continue
        config, _, mode, probability = recipe(variant)
        bank, meta = fitted_bank(mode)
        verify_run(variant,run,config,bank,meta,probability)
        result = read(run/'paired_panel.json')
        if result['variant'] != variant or tuple(map(int,result['panels'])) != STEPS:
            raise ValueError(f'Incomplete matched S09 results at {run}')
        dev_seeds = list(range(config['eval_start'],config['eval_start']+config['eval_count']))
        for step in STEPS:
            weights = run/f'step_{step:09d}'/'params.pkl'
            test = OUTPUT/'heldout'/variant/f'step_{step:09d}'
            measured = dict(heldout=verified_replay(test,weights,start,count),
                            development=paired_cases(read(weights.with_name('episodes.json')),dev_seeds))
            if any({str(seed): score for seed, score in points.items()} != result['panels'][str(step)][stage]
                   for stage, points in measured.items()):
                raise ValueError(f'Paired S09 panel disagrees with its physical rollouts at {test}')
        panels[variant] = result['panels']
        provenance[variant] = digest(run/'paired_panel.json')
    if 'open' not in panels or (not allow_partial and panels.keys() != VARIANTS.keys()):
        raise ValueError(f'Missing verified S09 panels: {list(VARIANTS.keys()-panels.keys())}')
    comparisons = {}
    for arm, control in (('recovery_uniform','original_uniform'),
                         ('recovery_balanced','original_balanced'),('recovery_balanced','recovery_uniform'),
                         ('recovery_uniform','open'),('recovery_balanced','open'),
                         ('original_uniform','open'),('original_balanced','open')):
        if arm not in panels or control not in panels:
            continue
        comparisons[f'{arm}/{control}'] = {stage: {step: paired(panels[arm][str(step)][stage],
                                                               panels[control][str(step)][stage])
                                                    for step in STEPS} for stage in ('development','heldout')}
    for stage in ('development','heldout'):
        if any(points['0'][stage] != panels['open']['0'][stage] for points in panels.values()):
            raise ValueError(f'Policy initial performance changed under a training-only reset at {stage}')
    final = panels.keys() == VARIANTS.keys()
    save(OUTPUT/('comparison.json' if final else 'verified_progress.json'),
         dict(steps=STEPS, complete=final, invalidated_legacy_variants=invalidated, panel_sha256=provenance,
         counts={name:{step:{stage:sum(values.values()) for stage,values in point.items()}
                       for step,point in points.items()} for name,points in panels.items()}, comparisons=comparisons))


def main():
    parser = ArgumentParser(description=__doc__)
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument('--variant', choices=tuple(VARIANTS))
    mode_group.add_argument('--report', action='store_true')
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    if args.report:
        report(args.allow_partial)
        return
    cfg, opts, mode, _ = recipe(args.variant)
    if args.preflight:
        print(args.variant, mode, cfg['steps'], cfg['seed'], flush=True)
        return
    if jax.default_backend() != 'cpu':
        raise ValueError('Use the same CPU backend for the five S09 variants')
    run = train(args.variant)
    start, count = read(SUITE/'S09/protocol.json')['test_strata']['uniform']
    development = list(range(cfg['eval_start'],cfg['eval_start']+cfg['eval_count']))
    if set(development) & set(range(start,start+count)):
        raise ValueError('Independent and development test seeds overlap')
    panels = {}
    for step in STEPS:
        trial = evaluate(run,step,start,count,opts)
        recent = run/f'step_{step:09d}'/'episodes.json'
        panels[step] = {'heldout': trial, 'development': paired_cases(read(recent),development)}
    save(run/'paired_panel.json',dict(variant=args.variant, development_cases=len(development),
         heldout_cases=count, panels=panels,
         heldout_gain_over_initial=paired(panels[STEPS[-1]]['heldout'],panels[0]['heldout'])))


if __name__ == '__main__':
    main()
