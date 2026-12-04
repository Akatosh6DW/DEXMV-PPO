"""Compare the S19 S15 base and anti-disturbance curves on paired resets."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from analyze_s15_registered import case_auc, holm, paired_inference
from evaluate_s15_registered import checkpoint_steps
from evaluate_s19_s15 import ARMS, FIT, OUTPUT, bind_comparison, comparison_path, completed, locked_history, selected_jobs
from report_s19_cube import convergence
from run_s15_registered import OUT as ARCHIVE, digest
from run_s19_s15_matrix import load_archive, reference_aliases


METRICS = {'nominal': 'success30', 'push960': 'clean_sustained_post_event_success',
           'triple6': 'clean_multi_event_success'}
CONTROLS = dict(recovery=('residual', 'guided', 'ppo'), nominal=('residual',),
                residual=('ppo',), guided=('residual', 'ppo'), ppo=('residual',))


def read_json(path):
    return json.loads(path.read_text())


def qpos(path, seeds):
    with np.load(path/'initial_states.npz', allow_pickle=False) as saved:
        if saved['seeds'].tolist() != seeds or not np.isfinite(saved['qpos']).all():
            raise ValueError(f'S15 initial-state evidence differs from the frozen population: {path}')
        return saved['qpos']


def cases(path, condition, seeds, anchor):
    np.testing.assert_allclose(qpos(path, seeds), anchor, atol=2e-7, rtol=0.)
    data = read_json(path/'episodes.json')
    metric = METRICS[condition]
    if [row['seed'] for row in data] != seeds or any(type(row[metric]) is not bool for row in data):
        raise ValueError(f'Invalid or incomplete paired S15 episodes: {path}')
    return np.asarray([row[metric] for row in data], dtype=np.float64)


def read_matrix(archive, frozen, *, allow_partial=False):
    curves, transfer = {}, {}
    seeds = frozen['seeds']
    lock = digest(comparison_path())
    archive_run = ARCHIVE/'heldout/base_residual_s16011/step_000000000'
    anchors = {condition: qpos(archive_run/condition, seeds) for condition in ('nominal', 'push960')}
    anchors['triple6'] = qpos(ARCHIVE/'heldout_transfer/base_residual_s16011', seeds)
    sources = {}
    for arm in ARMS:
        for repeat in (1, 2, 3):
            physical_arm = frozen['reference_aliases'].get(arm, arm)
            root = OUTPUT/'repeats'/f'r{repeat}'/physical_arm/'heldout'
            for name, job in selected_jobs(archive, repeat, arm).items():
                stage = job['stage']
                manifest = dict(frozen['comparisons'][f'r{repeat}/{arm}'][name], lock_sha256=lock)
                for step in checkpoint_steps(stage):
                    folder = root/stage/f'step_{step:09d}'
                    if not completed(folder, manifest, step, 'curves', seeds):
                        if allow_partial:
                            continue
                        raise ValueError(f'Missing S15 independent checkpoint: {folder}')
                    for condition in ('nominal', 'push960'):
                        panel = folder/f'step_{step:09d}'/condition
                        values = cases(panel, condition, seeds, anchors[condition])
                        curves.setdefault((arm, stage, condition, repeat), []).append(values)
                        sources[str(panel/'episodes.json')] = digest(panel/'episodes.json')
                path = root/stage/'transfer'
                if not completed(path, manifest, job['steps'][-1], 'transfer', seeds):
                    if allow_partial:
                        continue
                    raise ValueError(f'Missing S15 triple-push test: {path}')
                transfer[arm, stage, repeat] = cases(path, 'triple6', seeds, anchors['triple6'])
                sources[str(path/'episodes.json')] = digest(path/'episodes.json')
    return curves, transfer, sources


def panel_coverage(archive, aliases, sources):
    expected = sum(
        2*len(checkpoint_steps(job['stage'])) + 1
        for arm in ARMS if arm not in aliases
        for repeat in (1, 2, 3)
        for job in selected_jobs(archive, repeat, arm).values()
    )
    return dict(verified_panels=len(sources), expected_panels=expected)


def summarize(curves, transfer):
    arms, comparisons = {}, []
    for arm in ARMS:
        arms[arm] = dict(stages={}, triple_push={})
        for stage in ('base', 'adapt'):
            steps = np.asarray(checkpoint_steps(stage))
            summaries = arms[arm]['stages'][stage] = {}
            for condition in ('nominal', 'push960'):
                values = np.asarray([curves[arm, stage, condition, repeat] for repeat in (1, 2, 3)])
                rates = values.mean(axis=-1)
                summaries[condition] = dict(steps=steps.tolist(), counts_by_repeat=values.sum(axis=-1).astype(int).tolist(),
                    mean_curve=convergence(steps, rates.mean(axis=0), .75),
                    by_repeat=[convergence(steps, row, .75) for row in rates])
                for control in CONTROLS[arm]:
                    baseline = np.asarray([curves[control, stage, condition, repeat] for repeat in (1, 2, 3)])
                    for subtract_start in (False, True):
                        delta = case_auc(steps, values, subtract_start)-case_auc(steps, baseline, subtract_start)
                        comparisons.append(dict(arm=arm, comparator=control, stage=stage, condition=condition,
                            endpoint='auc_above_start' if subtract_start else 'auc', **paired_inference(delta)))
            arms[arm]['triple_push'][stage] = [int(transfer[arm, stage, repeat].sum()) for repeat in (1, 2, 3)]
        for condition in ('nominal', 'push960'):
            parent, zero, adapted = np.asarray([
                [curves[arm, stage, condition, repeat][index] for repeat in (1, 2, 3)]
                for stage, index in (('base', -1), ('adapt', 0), ('adapt', -1))])
            arms[arm].setdefault('zero_branch_vs_base', {})[condition] = paired_inference(zero-parent)
            arms[arm].setdefault('adaptation_endpoint_gain', {})[condition] = paired_inference(adapted-zero)
            arms[arm].setdefault('adaptation_endpoint_vs_base', {})[condition] = paired_inference(adapted-parent)
        delta = np.asarray([transfer[arm, 'adapt', repeat]-transfer[arm, 'base', repeat] for repeat in (1, 2, 3)])
        arms[arm]['triple_push']['adapt_vs_base'] = paired_inference(delta)
    return arms, comparisons


def paired_adaptation_comparisons(curves, transfer, controls=CONTROLS):
    """Compare within-policy endpoint changes on the same starts and repeat index."""
    repeats = (1, 2, 3)
    gains = {}
    for arm in controls:
        by_endpoint = {}
        for condition in ('nominal', 'push960'):
            branch = np.asarray([curves[arm, 'adapt', condition, repeat] for repeat in repeats], dtype=float)
            parent = np.asarray([curves[arm, 'base', condition, repeat][-1] for repeat in repeats], dtype=float)
            by_endpoint[condition, 'adapt_step_zero'] = branch[:, -1] - branch[:, 0]
            by_endpoint[condition, 'base_endpoint'] = branch[:, -1] - parent
        before, after = (np.asarray([transfer[arm, stage, repeat] for repeat in repeats], dtype=float)
                         for stage in ('base', 'adapt'))
        by_endpoint['triple6', 'base_endpoint'] = after - before
        gains[arm] = by_endpoint

    comparisons = []
    for arm, comparators in controls.items():
        for comparator in comparators:
            for (condition, reference), values in gains[arm].items():
                baseline = gains[comparator][condition, reference]
                comparisons.append(dict(arm=arm, comparator=comparator, condition=condition,
                    reference=reference, arm_gain=float(values.mean()), comparator_gain=float(baseline.mean()),
                    **paired_inference(values-baseline)))
    return comparisons


def registered_primary(comparisons):
    """Carry the four frozen S15 primary tests into the same-backend rerun."""
    indexed = {(row['stage'], row['condition'], row['endpoint'], row['arm']): row
               for row in comparisons if row['comparator'] == 'ppo'}
    selected = [indexed[stage, condition, endpoint, arm]
                for stage, condition, endpoint in (('base', 'nominal', 'auc'),
                                                    ('adapt', 'push960', 'auc_above_start'))
                for arm in ('guided', 'residual')]
    adjusted = holm([row['exact_seed_sign_p'] for row in selected])
    return [dict(row, holm_p=p) for row, p in zip(selected, adjusted, strict=True)]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT/'comparison_results.json')
    parser.add_argument('--coverage', action='store_true', help='Verify available held-out panels and print counts')
    args = parser.parse_args()
    path = comparison_path()
    if args.coverage and not path.is_file():
        archive = load_archive()
        coverage = panel_coverage(archive, reference_aliases(FIT), {})
        print(json.dumps(dict(**coverage, comparison_frozen=False)))
        return
    archive, history_lock = locked_history()
    frozen = read_json(path)
    if frozen != bind_comparison(archive, history_lock, FIT):
        raise ValueError('S15 comparison metadata changed after freezing')
    curves, transfer, sources = read_matrix(archive, frozen, allow_partial=args.coverage)
    if args.coverage:
        coverage = panel_coverage(archive, frozen['reference_aliases'], sources)
        print(json.dumps(dict(**coverage, comparison_frozen=True)))
        return
    arms, comparisons = summarize(curves, transfer)
    receipt_paths = (Path(episode_path).with_name('trajectories.receipt.json') for episode_path in sources)
    receipts = {str(path): digest(path) for path in receipt_paths}
    report = dict(comparison_protocol_sha256=digest(path), seeds=frozen['seeds'],
                  reference_aliases=frozen['reference_aliases'],
                  trajectory_retention=frozen['trajectory_retention'],
                  arms=arms, primary_comparisons=registered_primary(comparisons),
                  paired_curve_comparisons=comparisons,
                  paired_adaptation_comparisons=paired_adaptation_comparisons(curves, transfer),
                  test_episode_sha256=sources, trajectory_receipt_sha256=receipts)
    temporary = args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2)+'\n')
    temporary.replace(args.output)
    print('Verified S15 stage curves and transfer endpoints:', len(curves), len(transfer), flush=True)


if __name__ == '__main__':
    main()
