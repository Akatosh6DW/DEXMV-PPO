"""Replay the frozen S03 independent panels using S19 checkpoints."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from unittest.mock import patch

from report_s19_s03_transfer import CONDITIONS, STUDY
from run_s19_early_cube import wait_for_memory
from run_s19_guidance_history import digest, read, save


GROUPS = {'pure': 'ppo_tuned', 'guided': 'guided_tuned', 'residual': 'residual_tuned'}


def frozen_protocol():
    manifest = STUDY/'evaluation_protocol.json'
    protocol = read(manifest)
    for name in ('confirmation_protocol', 'force_selection'):
        if digest(STUDY/f'{name}.json') != protocol[f'{name}_sha256']:
            raise ValueError(f'Historical S03 inputs changed: {name}')
    return manifest, protocol['jobs']


def replay_evaluator(model, reference, *, reuse_compilation=False, reuse_audit_loads=False):
    import run_orca_s03_eval as historical
    from s19_ppo_resume import instrument

    contact_audit = None
    initial_gate = historical.initial_gate
    if reuse_audit_loads:
        from orca_s03_contact_audit import SingleDecodeContactAudit

        contact_audit = SingleDecodeContactAudit
        gate = None

        def initial_gate(env):
            # Each replay closure serves a single registered scene and reference.
            nonlocal gate
            if gate is None:
                gate = historical.initial_gate(env)
            return gate
    evaluator = historical.evaluator
    if reuse_compilation:
        factory, _ = instrument(historical.evaluator, (
            ('def evaluator(env, net, seeds, *, replay=False):', 'def evaluator(env, net, *, replay=False):'),
            ('    def evaluate(params, action_table):', '    def evaluate(params, action_table, seeds):'),
        ))
        compiled = None

        def evaluator(env, net, seeds):
            nonlocal compiled
            import numpy as np

            if compiled is None:
                compiled = factory(env, net)
            reset_seeds = np.asarray(seeds, dtype=np.int32)
            return lambda params, actions: compiled(params, actions, reset_seeds)

    def save_summary(path, summary):
        if reuse_compilation:
            summary['reused_evaluation_compilation'] = True
        if reuse_audit_loads:
            summary['reused_audit_contact_loads'] = True
        save(path, summary)

    preview = '        np.savez_compressed(directory / "preview_trajectories.npz", **{k: v[:4] for k, v in trace.items()})'
    evaluate, _ = instrument(historical.main, (
        ('jax.default_backend() != "gpu"', 'jax.default_backend() != "cpu"'),
        ('Expected aero_rl GPU backend', 'Expected S19 CPU interpreter'),
        ('    gate = initial_gate(env)\n',
         '    if contact_audit is not None:\n'
         '        env.native = contact_audit(env.native)\n'
         '    gate = initial_gate(env)\n'),
        ('        prior = json.loads(config.read_text())\n',
         '        prior = json.loads(config.read_text())\n'
         '        if "initial_gate" in prior:\n'
         '            for dimension in ("actor_dim", "critic_dim"):\n'
         '                prior.setdefault(dimension, prior["initial_gate"][dimension])\n'),
        (preview, '        if save_preview:\n    '+preview),
        ('    (out / "summary.json").write_text(json.dumps(summary, indent=2)+"\\n")',
         '    save_summary(out / "summary.json", summary)'),
    ), MODEL=model, REFERENCE=reference, save_preview=True, save_summary=save_summary,
        evaluator=evaluator, contact_audit=contact_audit, initial_gate=initial_gate)
    return evaluate


def complete(directory, job_path, first, count, paired):
    summary = directory/'summary.json'
    if not summary.exists():
        return False
    try:
        saved = read(summary)
    except json.JSONDecodeError:
        # Older runs wrote the commit marker directly and can leave a truncated file.
        return False
    modes = ('nominal_closed', 'nominal_replay', 'pushed_closed', 'pushed_replay') if paired else ('evaluation',)
    if (saved['status'] != 'completed' or saved['job_sha256'] != digest(job_path)
            or set(saved['summaries']) != set(modes)):
        raise ValueError(f'Existing block has a different protocol: {directory}')
    for mode in modes:
        rows = read(directory/mode/'episodes.json')
        if [row['seed'] for row in rows] != list(range(first, first+count)):
            raise ValueError(f'Episode list does not match the archived reset panel: {directory}')
    return True


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget', type=int, nargs='+', required=True)
    parser.add_argument('--condition', choices=CONDITIONS, nargs='+', required=True)
    family = parser.add_mutually_exclusive_group()
    family.add_argument('--fixed-ppo', action='store_true', help='Use the historical untuned PPO job family')
    family.add_argument('--control', choices=('bc', 'zero'),
                        help='Use the initial BC checkpoint or the reference alone')
    parser.add_argument('--batch', type=int, default=20)
    parser.add_argument('--preview-first-block', action='store_true',
                        help='Save preview trajectories at the first block of each panel')
    parser.add_argument('--reuse-compilation', nargs='+', choices=CONDITIONS[:-1], default=(),
                        help='Reuse the evaluator across reset blocks for the selected conditions')
    parser.add_argument('--reuse-audit-loads', nargs='+', choices=CONDITIONS[:-1], default=(),
                        help='Use the verified single-pass contact audit for these conditions')
    parser.add_argument('--audit-only', action='store_true',
                        help='Verify the registered blocks and report what would resume without running physics')
    parser.add_argument('--minimum-memory-kib', type=int,
                        help='Wait for enough host memory before each pending replay block')
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error('Use a positive number of cases per replay block')
    if args.minimum_memory_kib is not None and args.minimum_memory_kib <= 0:
        parser.error('Available memory threshold must be positive')
    if not set(args.reuse_compilation) <= set(args.condition):
        parser.error('Compilation reuse must apply to a requested condition')
    if not set(args.reuse_audit_loads) <= set(args.reuse_compilation):
        parser.error('Contact load reuse requires a condition with compilation reuse')
    config = read(args.run/'run_config.json')
    if args.fixed_ppo and config['method'] != 'pure':
        raise ValueError('Only the pure PPO family has a fixed historical arm')
    if args.control and config['method'] != {'bc': 'guided', 'zero': 'residual'}[args.control]:
        parser.error('Use a guided run for BC and a residual run for the reference-only control')
    group = args.control or ('ppo_fixed' if args.fixed_ppo else GROUPS[config['method']])
    manifest, jobs = frozen_protocol()
    selected = [job for job in jobs if job['seed'] == config['seed']
                and job['group'] == group and job['condition'] in args.condition and job['budget'] in args.budget]
    expected = {(condition, budget) for condition in args.condition for budget in args.budget}
    if len(selected) != len(expected) or {(job['condition'], job['budget']) for job in selected} != expected:
        parser.error('Each requested condition and budget pair must match a frozen job')
    model, reference = Path(config['model']), Path(config['reference'])
    for path, expected in ((model, config['model_sha256']), (reference, config['reference_sha256'])):
        if digest(path) != expected:
            raise ValueError(f'Checkpoint source changed: {path}')
    manifest_hash = digest(manifest)

    jobs_dir = args.output/'jobs'
    if not args.audit_only:
        jobs_dir.mkdir(parents=True, exist_ok=True)
    progress = dict(committed=0, interrupted=0, pending=0)
    first_missing = None
    for job in selected:
        condition, budget = job['condition'], job['budget']
        reuse_compilation = condition in args.reuse_compilation
        reuse_audit_loads = condition in args.reuse_audit_loads
        if reuse_compilation and job.get('paired_replay'):
            raise ValueError('Counterfactual replay requires separate closed and open-loop evaluators')
        evaluate = None
        checkpoint = (args.run/f'step_{budget:09d}/params.pkl').resolve() if 'checkpoint' in job else None
        checkpoint_hash = digest(checkpoint) if checkpoint else None
        stop = job['eval_start']+job['eval_count']
        for first in range(job['eval_start'], stop, args.batch):
            count = min(args.batch, stop-first)
            key = f'{condition}_{budget}_{first}'
            output = args.output/key
            job_path = jobs_dir/f'{key}.json'
            adapted = dict(job, output=str(output.resolve()), eval_start=first, eval_count=count,
                           source_protocol_sha256=manifest_hash, source_checkpoint_sha256=checkpoint_hash)
            if checkpoint:
                adapted['checkpoint'] = str(checkpoint)
            if job_path.exists() and read(job_path) != adapted:
                raise ValueError(f'Replay specification changed: {job_path}')
            if complete(output, job_path, first, count, job.get('paired_replay', False)):
                progress['committed'] += 1
                continue
            progress['interrupted' if output.exists() else 'pending'] += 1
            if first_missing is None:
                first_missing = key
            if args.audit_only:
                continue
            wait_for_memory(args.minimum_memory_kib, 'S03 independent replay')
            save(job_path, adapted, freeze=True)
            if output.exists():
                suffix = output.stat().st_mtime_ns
                output.rename(output.with_name(f'{output.name}.interrupted.{suffix}'))
            if evaluate is None:
                evaluate = replay_evaluator(model, reference, reuse_compilation=reuse_compilation,
                                            reuse_audit_loads=reuse_audit_loads)
            evaluate.__globals__['save_preview'] = not args.preview_first_block or first == job['eval_start']
            with patch.object(sys, 'argv', [sys.argv[0], '--job', str(job_path)]):
                evaluate()
            if not complete(output, job_path, first, count, job.get('paired_replay', False)):
                raise RuntimeError(f'Replay did not complete: {output}')
        if reuse_compilation and evaluate is not None:
            from jax import clear_caches

            evaluate = None
            clear_caches()
    if args.audit_only:
        print(json.dumps(dict(seed=config['seed'], family=group, output=str(args.output),
                              first_missing=first_missing, **progress)), flush=True)


if __name__ == '__main__':
    main()
