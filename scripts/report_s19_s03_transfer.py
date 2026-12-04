"""Verify S03 shape transfer and closed-loop replay against their frozen jobs."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from report_s19_cube import paired


SUITE = Path(__file__).resolve().parents[1]/'artifacts/orca_benchmark_suite'
PROJECT = SUITE.parents[1]
STUDY = SUITE/'S03'
CONDITIONS = ('B0_nominal', 'B1_position', 'B2_yaw', 'B3_friction', 'B4_mass', 'B5_push',
              'X_cuboid', 'X_sphere', 'mechanism')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_arm(directory, job, frozen_hash, *, run=None, contact_rows=None, initial_qpos=None, feedback_rows=None):
    condition, budget = job['condition'], job['budget']
    patterns = sorted((directory/'jobs').glob(f'{condition}_{budget}_*.json'))
    modes = ('nominal_closed', 'nominal_replay', 'pushed_closed', 'pushed_replay') if job.get(
        'paired_replay') else ('evaluation',)
    scores = {mode: {} for mode in modes}
    reset_hashes = {}
    weights = None
    for path in patterns:
        adapted = json.loads(path.read_text())
        block = directory/path.stem
        spec = block/'summary.json'
        if not spec.is_file():
            continue
        for key in set(job)-{'checkpoint', 'output', 'eval_start', 'eval_count'}:
            if job[key] != adapted[key]:
                raise ValueError(f'Altered archived replay setting {key}: {path}')
        if (adapted['source_protocol_sha256'] != frozen_hash or
                Path(adapted['output']) != block.resolve()):
            raise ValueError(f'Replay block provenance differs: {path}')
        checkpoint = Path(adapted['checkpoint']) if 'checkpoint' in job else None
        checkpoint_hash = digest(checkpoint) if checkpoint is not None else None
        if (checkpoint_hash != adapted['source_checkpoint_sha256']
                or (weights is not None and weights != checkpoint_hash)):
            raise ValueError(f'The checkpoint changed within the same replay: {path}')
        if checkpoint is not None and (checkpoint.parent.name != f'step_{budget:09d}'
                                       or (run is not None and checkpoint.parent.parent != run.resolve())):
            raise ValueError(f'Unexpected training checkpoint: {path}')
        if run is not None:
            training = run/'run_config.json'
            cfg = json.loads(training.read_text())
            recorded = json.loads((block/'run_config.json').read_text())
            method = {'zero': 'residual', 'ppo': 'pure', 'bc': 'guided'}.get(job['method'], job['method'])
            if (recorded['job_sha256'] != digest(path)
                    or cfg['seed'] != job['seed'] or cfg['backend'] != 'cpu' or cfg['method'] != method
                    or recorded['training_model_sha256'] != cfg['model_sha256']
                    or recorded['reference_sha256'] != cfg['reference_sha256']
                    or digest(PROJECT/recorded['reference']) != cfg['reference_sha256']
                    or recorded['model_sha256'] != digest(PROJECT/recorded['model'])
                    or recorded.get('checkpoint_sha256') != checkpoint_hash
                    or (checkpoint is not None and recorded['training_config_sha256'] != digest(training))):
                raise ValueError(f'Replay model, reference, or training recipe changed: {block}')
        weights = checkpoint_hash
        summary = json.loads(spec.read_text())
        if (summary['status'] != 'completed' or summary['job_sha256'] != digest(path)
                or set(summary['summaries']) != set(modes)):
            raise ValueError(f'The frozen job did not complete as specified: {block}')
        first, count = adapted['eval_start'], adapted['eval_count']
        seeds = list(range(first, first+count))
        if feedback_rows is not None and job.get('paired_replay'):
            packet = json.loads((block/'feedback_diagnostic.json').read_text())
            if [row['seed'] for row in packet] != seeds:
                raise ValueError(f'Counterfactual action diagnostics use different resets: {block}')
            for row in packet:
                steps, change = row['common_post_push_steps'], row['feedback_change_rms_rad']
                if (not 0 <= steps <= 600 or not 0 <= row['recorded_source_active_steps'] <= 800
                        or (change is None) != (steps == 0)
                        or (change is not None and (not np.isfinite(change) or change < 0))):
                    raise ValueError(f'Invalid counterfactual action diagnostic: {block}')
            feedback_rows.extend(packet)
        for mode in modes:
            result = block/mode
            data = json.loads((result/'episodes.json').read_text())
            if ([d['seed'] for d in data] != seeds or any(
                    not isinstance(d['clean_success30'], bool) for d in data)
                    or set(seeds) & scores[mode].keys()):
                raise ValueError(f'Invalid or duplicate replay evidence: {result}')
            cases = {d['seed']: d['clean_success30'] for d in data}
            if not np.isclose(sum(cases.values())/count, summary['summaries'][mode]['clean_success30']):
                raise ValueError(f'Episode successes do not match completion summary: {result}')
            scores[mode].update(cases)
            if contact_rows is not None:
                contact_rows.setdefault(mode, []).extend(data)
            with np.load(result/'initial_states.npz', allow_pickle=False) as arrays:
                if arrays['seeds'].tolist() != seeds or not np.isfinite(arrays['qpos']).all():
                    raise ValueError(f'Unexpected initial qpos: {result}')
                for seed, row in zip(seeds, arrays['qpos'], strict=True):
                    fingerprint = sha256(row.tobytes()).hexdigest()
                    if reset_hashes.setdefault(seed, fingerprint) != fingerprint:
                        raise ValueError(f'Changing feedback changed the paired reset: {result}')
                    if initial_qpos is not None and mode == modes[0]:
                        initial_qpos[seed] = row
    expected = set(range(job['eval_start'], job['eval_start']+job['eval_count']))
    if not set(reset_hashes) <= expected:
        raise ValueError(f'Replay evaluated resets outside the archived panel: {directory}')
    return scores, reset_hashes, weights


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--mapped', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--conditions', nargs='+', choices=CONDITIONS, default=CONDITIONS[-3:])
    parser.add_argument('--budget', nargs='+', type=int, help='Restrict the report to these archived budgets')
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--replace', action='store_true', help='Refresh this derived report')
    args = parser.parse_args()
    plan = STUDY/'evaluation_protocol.json'
    plan_hash = digest(plan)
    frozen = json.loads(plan.read_text())
    for name in ('confirmation_protocol', 'force_selection'):
        if digest(STUDY/f'{name}.json') != frozen[f'{name}_sha256']:
            raise ValueError(f'Archived input changed: {name}')
    selected = [job for job in frozen['jobs'] if job['seed'] == args.seed
                and job['group'] == 'residual_tuned'
                and job['condition'] in args.conditions
                and (args.budget is None or job['budget'] in args.budget)]
    if {job['condition'] for job in selected} != set(args.conditions):
        raise ValueError('Some selected tests are absent from the registered residual jobs')
    if args.budget is not None and {job['budget'] for job in selected} != set(args.budget):
        raise ValueError('Some selected budgets are absent from the registered residual jobs')
    panels = {}
    for job in selected:
        mapped, mapped_qpos, mapped_hash = read_arm(args.mapped, job, plan_hash)
        original, original_qpos, original_hash = read_arm(args.original, job, plan_hash)
        shared = set(mapped_qpos) & set(original_qpos)
        if any(mapped_qpos[seed] != original_qpos[seed] for seed in shared):
            raise ValueError(f'Independent reset mismatch for {job["condition"]} at {job["budget"]}')
        complete = len(shared) == job['eval_count']
        presence = dict(mapped=len(mapped_qpos), original=len(original_qpos), expected=job['eval_count'])
        record = dict(complete=complete, case_coverage=presence, weights=dict(mapped=mapped_hash,
                      original=original_hash), modes={})
        for mode in mapped:
            a, b = mapped[mode], original[mode]
            record['modes'][mode] = dict(mapped=sum(a.values()), original=sum(b.values()))
            if complete:
                record['modes'][mode]['paired'] = paired(a, b)
        if complete and job.get('paired_replay'):
            record['feedback_gain'] = {label: {context: paired(cases[f'{context}_closed'],
                cases[f'{context}_replay']) for context in ('nominal', 'pushed')}
                for label, cases in (('mapped', mapped), ('original', original))}
        panels[f"{job['condition']}/{job['budget']}"] = record
    full = all(r['complete'] for r in panels.values())
    if not full and not args.allow_partial:
        raise ValueError('Frozen replay coverage is incomplete')
    report = dict(complete=full, training_seed=args.seed, evaluation_protocol_sha256=plan_hash, panels=panels)
    with args.output.open('w' if args.replace else 'x') as stream:
        stream.write(json.dumps(report, indent=2)+'\n')
    for panel, record in panels.items():
        print(panel, record['case_coverage'], record['modes'], flush=True)


if __name__ == '__main__':
    main()
