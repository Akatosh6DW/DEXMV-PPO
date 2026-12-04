"""Audit committed fixed-wrist CAP results and locate the incomplete grasp stage."""

from argparse import ArgumentParser
import csv
from hashlib import file_digest
import os
from pathlib import Path

import numpy as np

from report_s19_cap_development import stage_counts
from report_s19_cube import convergence
from run_s19_fixed_cap import STEPS, SUITE, evaluation, fitted, paired_convergence, write
from s19_fixed_cap_scout import TESTING, TRAINING, audit, digest, read


CPU_ARMS = ('recovery_R1', 'original_cpu')
ARCHIVE_ARMS = ('archived_residual', 'archived_guided', 'archived_pure')


def checked_trace(folder, report, expected):
    path = folder/'trajectories.npz'
    if digest(folder/'model.mjb') != report['model_sha256']:
        raise ValueError(f'CAP physical model changed at {folder}')
    with path.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != report['trace_sha256']:
            raise ValueError(f'CAP trace changed at {folder}')
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as trace:
            counts = stage_counts(trace)
            initial = trace['reset_qpos'][:, 0].copy()
            alive = trace['alive'].astype(bool)
            valid = trace['valid'].astype(bool)
            holds = trace['hold_sec']
            success = alive[:, -1] & valid[:, -1] & (holds[:, -1] >= 1.)
            released = (alive & trace['released'].astype(bool)).any(axis=1)
            best = np.max(np.where(alive, holds, 0), axis=1)
        # Release this archive's file cache before hashing the next trajectory.
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    if len(initial) != expected or alive.shape != (expected, 400):
        raise ValueError(f'Wrong CAP trace coverage at {folder}')
    stored = report['independent_audit']['episodes']
    np.testing.assert_array_equal(success, stored['success'][:expected])
    np.testing.assert_array_equal(released, stored['released'][:expected])
    np.testing.assert_allclose(best, stored['best_hold'][:expected], atol=2e-6, rtol=0)
    counts['ever_held_one_second'] = int(np.count_nonzero(best >= 1.))
    counts['valid_at_end'] = int(np.count_nonzero(alive[:, -1] & valid[:, -1]))
    counts['longest_valid_hold_sec'] = float(best.max())
    return counts, initial


def archived_evidence(protocol, metrics):
    stages, anchors, aggregates = {}, {}, {}
    test_seeds = protocol['evaluation_seeds']
    for shard in sorted(TESTING.glob('evaluations_*')):
        for job in read(shard/'manifest.json')['jobs']:
            folder = shard/job['label']
            report = read(folder/'report.json')
            key = job['run'], job['scenario'], job['baseline']
            run = TRAINING/job['run']
            config = read(run/'run_config.json')
            weight = run/f"step_{config['steps']:09d}"/'params.pkl'
            if (report['seeds'] != test_seeds or report['model_source_sha256'] != config['model_sha256']
                    or report['reference_sha256'] != config['reference_sha256']
                    or report['checkpoint_sha256'] != (digest(weight) if key[-1] is None else None)
                    or report['metrics'] != metrics[key]):
                raise ValueError(f'CAP archive panel inputs disagree at {folder}')
            counts, initial = checked_trace(folder, report, len(test_seeds))
            anchor = anchors.setdefault(job['scenario'], initial)
            np.testing.assert_array_equal(anchor, initial)
            stored = report['independent_audit']['episodes']
            counts['complete_success'] = sum(stored['success'])
            outcomes = ('cases', 'released', 'reached_clearance', 'reached_clearance_with_pair',
                        'entered_valid_hold', 'ever_held_one_second', 'valid_at_end', 'complete_success')
            aggregate = aggregates.setdefault(key[-1] or config['method'], dict.fromkeys(outcomes, 0))
            for field in outcomes:
                aggregate[field] += counts[field]
            aggregate['longest_valid_hold_sec'] = max(aggregate.get('longest_valid_hold_sec', 0.),
                                                       counts['longest_valid_hold_sec'])
            stages['/'.join(str(value) for value in key)] = dict(**counts, trace_sha256=report['trace_sha256'])
    return stages, anchors, aggregates


def verify_training(run, arm, seed, protocol, mapping):
    train = read(run/'run_config.json')
    receipt = train['s19']
    proof = read(run/'complete.json')
    expected = dict(protocol['configuration'], seed=seed, steps=STEPS[-1], method='residual')
    if (any(train[key] != value for key, value in expected.items())
            or receipt['mapping'] != (mapping if arm == 'recovery_R1' else None)
            or receipt['original_protocol_sha256'] != digest(TRAINING/'protocol.json')
            or receipt['wrapper_sha256'] != digest(Path(__file__).with_name('run_s19_fixed_cap.py'))
            or not proof['complete'] or proof['last']['step'] != STEPS[-1]
            or proof['final_params_sha256'] != digest(run/f'step_{STEPS[-1]:09d}'/'params.pkl')):
        raise ValueError(f'Wrong fixed-wrist CAP training recipe at {run}')
    with (run/'metrics.csv').open() as stream:
        rows = [{k: int(v) if k == 'step' else float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    if tuple(row['step'] for row in rows) != STEPS or rows[-1] != proof['last']:
        raise ValueError(f'CAP development grid or final score differs at {run}')
    checks = {}
    for row in rows:
        step = row['step']
        folder = run/f'step_{step:09d}'
        data = read(folder/'episodes.json')
        if any(len(values) != train['eval_count'] for values in data.values()):
            raise ValueError(f'Wrong CAP development case count at {folder}')
        np.testing.assert_allclose([np.mean(data[key]) for key in ('success', 'released', 'best_hold')],
                                   [row[key] for key in ('success', 'release_rate', 'mean_best_hold_s')],
                                   atol=1e-6, rtol=0)
        checks[step] = dict(success=sum(data['success']), release=sum(data['released']),
                            weight_sha256=digest(folder/'params.pkl'))
    return checks


def report_progress(protocol, endpoints):
    mapped, binding = fitted(protocol)
    archived, anchors, totals = archived_evidence(protocol, endpoints)
    training, results, curves, current_resets = {}, {}, {}, {}
    heldout = SUITE/'heldout'
    seeds = protocol['evaluation_seeds']

    def measured(run, path, scene, step, prior=None, baseline=None):
        if not (path/'report.json').is_file():
            return None
        metrics = evaluation(run, path, scene, step, protocol, prior, baseline)
        proof = read(path/'report.json')
        if proof['seeds'] != seeds or proof['development']:
            raise ValueError(f'The CAP test panel differs from its archived setup: {path}')
        preview, initial = checked_trace(path, proof, 2)
        with np.load(path/'initial_states.npz', allow_pickle=False) as data:
            qpos = data['qpos']
            np.testing.assert_array_equal(initial, qpos[:2])
        np.testing.assert_array_equal(qpos, current_resets.setdefault(scene, qpos))
        np.testing.assert_allclose(qpos, anchors[scene], atol=1e-7, rtol=0)
        episodes = proof['independent_audit']['episodes']
        return dict(metrics=metrics, tested_cases=len(seeds),
                    complete_success=sum(episodes['success']), release=sum(episodes['released']),
                    entered_valid_hold=sum(v > 0 for v in episodes['best_hold']),
                    preview_stage_counts=preview, report_sha256=digest(path/'report.json'))

    archival_checkpoints = 0
    for seed in protocol['seeds']:
        for arm in (*CPU_ARMS, *ARCHIVE_ARMS):
            key = f'{arm}/{seed}'
            directory = f'{arm}_s{seed}'
            historical = arm in ARCHIVE_ARMS
            if historical:
                run = TRAINING/f"s{seed}_{arm.removeprefix('archived_')}"
            else:
                run = SUITE/'training'/directory
                if (run/'complete.json').is_file():
                    training[key] = verify_training(run, arm, seed, protocol, binding)
            nominal = {}
            for scene in protocol['scenarios']:
                for step in (STEPS if scene == 'nominal' else (STEPS[-1],)):
                    if historical and step == STEPS[-1]:
                        metrics = endpoints[run.name, scene, None]
                        archival_checkpoints += 1
                    else:
                        path = heldout/directory/scene/f'step_{step:09d}'
                        item = measured(run, path, scene, step, mapped if arm == 'recovery_R1' else None)
                        if item is None:
                            continue
                        results[f'{key}/{scene}/{step}'] = item
                        metrics = item['metrics']
                    if scene == 'nominal':
                        nominal[step] = metrics
            if tuple(nominal) == STEPS:
                scores = np.asarray([row['success'] for row in nominal.values()])
                curves[key] = dict(full_success=scores.tolist(),
                    release=[row['release_rate'] for row in nominal.values()],
                    convergence=convergence(np.asarray(STEPS), scores, .75))
    reference = SUITE/'training/recovery_R1_s401'
    for scene in protocol['scenarios']:
        item = measured(reference, heldout/'reference_R1'/scene, scene, 0, mapped, 'video')
        if item is not None:
            results[f'reference_R1/{scene}'] = item
    planned = len(protocol['seeds'])*(len(CPU_ARMS)+len(ARCHIVE_ARMS))*(len(STEPS)+len(anchors)-1)+len(anchors)
    return dict(mapping=binding, training=training, verified_new_panels=len(results),
                archived_checkpoints_reused=archival_checkpoints, expected_panels=planned,
                historical_stages=archived, historical_counts_by_arm=totals, heldout=results,
                complete_nominal_curves=curves, paired_convergence=paired_convergence(curves, protocol['seeds']))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=SUITE/'verified_progress.json')
    args = parser.parse_args()
    protocol, endpoints = audit()
    result = report_progress(protocol, endpoints)
    write(args.output, result)
    print(f'Fixed CAP verified {result["verified_new_panels"]} CPU panels and '
          f'{result["archived_checkpoints_reused"]} archived endpoints', flush=True)


if __name__ == '__main__':
    main()
