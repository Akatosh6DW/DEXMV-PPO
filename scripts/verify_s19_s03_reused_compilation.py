"""Check evaluator and contact-load reuse against two committed S03 batches."""

from argparse import ArgumentParser
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from replay_s19_s03_tests import complete, replay_evaluator
from report_s19_s03_transfer import CONDITIONS
from run_s19_early_cube import ARMS, CUBE, ROOT, S03, digest, frozen, read, s03_runs, wait_for_memory
from run_s19_guidance_history import save


SOURCES = ('replay_s19_s03_tests.py', 'run_orca_s03_eval.py', 'orca_s03_evaluation.py',
           'orca_s03_env.py', 'orca_s03_objects.py', 'orca_s03_contact_audit.py', 'orca_suite_env.py', 'orca_matched_env.py',
           'orca_native_physics.py', 'orca_contact_forces.py', 'verify_s19_s03_reused_compilation.py')
PROOF_DIR = CUBE/'S03_baseline_compilation'
PROOF_GROUPS = dict(ARMS, bc='bc')
SEED = 21001
BUDGET = 163_840
BATCH = 20


def binding(arm, condition):
    return dict(arm=arm, condition=condition, seed=SEED, budget=0 if arm == 'bc' else BUDGET, batch_size=BATCH,
                protocol_sha256=digest(S03/'evaluation_protocol.json'),
                source_sha256={source: digest(ROOT/'scripts'/source) for source in SOURCES})


def verified_conditions(arm, conditions):
    for condition in conditions:
        path = PROOF_DIR/arm/f'{condition}.json'
        if path.is_file():
            proof = read(path)
            starts = [record['first_seed'] for record in proof['comparisons']]
            if proof['binding'] == binding(arm, condition) and len(starts) == 2 and starts[1]-starts[0] == BATCH:
                yield condition


def compare_batch(path, archived, destination, evaluate):
    job = read(path)
    first = job['eval_start']
    if job['eval_count'] != BATCH or not complete(archived, path, first, BATCH, False):
        raise ValueError(f'Missing committed source for the compilation proof: {path}')
    adapted = destination.with_suffix('.json')
    save(adapted, dict(job, output=str(destination)))
    old_evidence, new_evidence = (root/'evaluation' for root in (archived, destination))
    has_preview = (old_evidence/'preview_trajectories.npz').is_file()
    evaluate.__globals__['save_preview'] = has_preview
    with patch.object(sys, 'argv', [sys.argv[0], '--job', str(adapted)]):
        evaluate()
    if not complete(destination, adapted, first, BATCH, False):
        raise ValueError(f'Missing completed compilation replay: {destination}')
    old_config, new_config = (read(root/'run_config.json') for root in (archived, destination))
    sources = ('checkpoint_sha256', 'model_sha256', 'training_model_sha256', 'reference_sha256')
    if any(old_config[key] != new_config[key] for key in sources):
        raise ValueError(f'Compilation replay source does not match the committed batch: {path}')
    if old_config['initial_gate'] != new_config['initial_gate']:
        raise ValueError(f'Cached initial-state gate differs from the archived batch: {path}')
    old, new = (read(root/'summary.json') for root in (archived, destination))
    if not new['reused_evaluation_compilation'] or not new['reused_audit_contact_loads']:
        raise ValueError(f'The replay did not use both optimizations: {path}')
    if old['summaries'] != new['summaries']:
        raise ValueError(f'Evaluator reuse changed a batch summary: {path}')
    if (old_evidence/'episodes.json').read_bytes() != (new_evidence/'episodes.json').read_bytes():
        raise ValueError(f'Compilation reuse changed the individual episode scores: {path}')
    evidence = ['initial_states.npz']
    if has_preview:
        evidence.append('preview_trajectories.npz')
    for name in evidence:
        with np.load(old_evidence/name, allow_pickle=False) as before, np.load(new_evidence/name, allow_pickle=False) as after:
            if set(before.files) != set(after.files):
                raise ValueError(f'Compilation reuse changed the saved arrays: {path} {name}')
            for field in before.files:
                np.testing.assert_array_equal(after[field], before[field], err_msg=f'{path} {name} {field}')
    if 'shape' in job and digest(archived/'evaluation_model.xml') != digest(destination/'evaluation_model.xml'):
        raise ValueError(f'Compilation reuse changed the transfer model: {path}')
    return dict(first_seed=first, source_job_sha256=digest(path), evidence=evidence,
                archived_sec=old['elapsed_sec'], reused_sec=new['elapsed_sec'])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=PROOF_GROUPS, required=True)
    parser.add_argument('--condition', choices=CONDITIONS[:-1], required=True)
    parser.add_argument('--minimum-memory-kib', type=int)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    if args.minimum_memory_kib is not None and args.minimum_memory_kib <= 0:
        parser.error('Available memory threshold must be positive')
    _, jobs, _ = frozen()
    earlier_bc = args.arm == 'bc'
    checkpoint = 0 if earlier_bc else BUDGET
    training_arm = 'guided' if earlier_bc else args.arm
    control = ('--control', 'bc') if earlier_bc else ()
    job = jobs[PROOF_GROUPS[args.arm], SEED, args.condition, checkpoint]
    if job.get('paired_replay'):
        parser.error('Counterfactual evaluations require separate compilation')
    if args.condition in verified_conditions(args.arm, (args.condition,)) and not args.audit_only:
        print(f'S03 compilation already verified for {args.arm}/{args.condition}', flush=True)
        return
    root = CUBE/f's{SEED}'
    suffix, = (directory for arm, directory, budget, conditions, extras in s03_runs(jobs, SEED)
               if arm == training_arm and budget == checkpoint and args.condition in conditions and extras == control)
    source = root/suffix
    starts = (job['eval_start'], job['eval_start']+BATCH)
    paths = [source/'jobs'/f'{args.condition}_{checkpoint}_{first}.json' for first in starts]
    for path, first in zip(paths, starts, strict=True):
        if not complete(source/path.stem, path, first, BATCH, False):
            raise ValueError(f'Incomplete compiled-evaluator fixture: {path}')
    if args.audit_only:
        print(f'S03 compilation fixtures verified for {args.arm}/{args.condition}: {2*BATCH} cases', flush=True)
        return
    config = read(root/training_arm/'run_config.json')
    model, reference = (Path(config[name]) for name in ('model', 'reference'))
    for source_path, key in ((model, 'model_sha256'), (reference, 'reference_sha256')):
        if digest(source_path) != config[key]:
            raise ValueError(f'Frozen compilation replay source changed: {source_path}')
    wait_for_memory(args.minimum_memory_kib, 'S03 compilation proof')
    evaluate = replay_evaluator(model, reference, reuse_compilation=True, reuse_audit_loads=True)
    with TemporaryDirectory(prefix='dexmv-s19-s03-compilation-') as work:
        comparisons = []
        for path in paths:
            wait_for_memory(args.minimum_memory_kib, 'S03 compilation proof')
            comparisons.append(compare_batch(path, source/path.stem, Path(work)/path.stem, evaluate))
    proof = PROOF_DIR/args.arm/f'{args.condition}.json'
    proof.parent.mkdir(parents=True, exist_ok=True)
    save(proof, dict(binding=binding(args.arm, args.condition), comparisons=comparisons))
    print(f'S03 compilation verified for {args.arm}/{args.condition}: {proof}', flush=True)


if __name__ == '__main__':
    main()
