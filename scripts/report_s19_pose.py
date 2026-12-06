"""Audit paired S09 and S10 held-out learning curves."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from evaluate_s19_pose import ROOT, archived_reset_file, digest
from report_s19_cube import convergence, paired


STEPS = (0, 40960, 81920, 122880, 163840)
DIRECTIONS = ('web', 'x', 'y', 'z')


def verify_episodes(episodes, seeds):
    if [row['seed'] for row in episodes] != seeds:
        raise ValueError('Replay episodes do not match the frozen reset seeds')
    for row in episodes:
        clean = (row['hold_sec'] >= 30. and row['final_valid'] and row['initial_penetration_m'] <= .001
                 and row['max_released_penetration_m'] <= .003 and not row['forbidden'])
        if clean != row['success30'] or row['released_rope_force_n'] != 0.:
            raise ValueError(f'Unsupported strict grasp criterion failed verification at seed {row["seed"]}')
    if 'full_path_success30' in episodes[0]:
        if any(row['full_path_success30'] != (row['success30'] and row['max_path_penetration_m'] <= .003)
               for row in episodes):
            raise ValueError('Path diagnostics disagree with the physical penetration limit')


def read_checkpoint(directory, run_name, step, task, stratum, seeds, archived_hash, *, diagnostics=False):
    path = directory/run_name/stratum/f'step_{step:09d}.json'
    data = json.loads(path.read_text())
    spec = data['protocol']
    if (spec['step'] != step or spec['task'] != task or spec['stratum'] != stratum
            or spec['seeds'] != seeds or spec['archived_protocol_sha256'] != archived_hash):
        raise ValueError(f'Evaluation differs from the independent panel: {path}')
    checkpoint = Path(spec['checkpoint'])
    if (checkpoint.parent.name != f'step_{step:09d}' or checkpoint.parent.parent.name != run_name
            or digest(checkpoint) != spec['checkpoint_sha256']):
        raise ValueError(f'Checkpoint provenance is invalid: {path}')
    run = checkpoint.parent.parent
    config = json.loads((run/'run_config.json').read_text())
    if spec['training_backend'] != config['backend']:
        raise ValueError(f'Unexpected training backend: {path}')
    mapping = run/'s19_mapping.json'
    if mapping.is_file():
        meta = json.loads(mapping.read_text())
        fit = Path(meta['fit'])
        reference = fit.with_name(f"{meta['mode']}_reference.npz")
        if (meta['task'] != task or digest(fit) != meta['fit_sha256']
                or digest(reference) != meta['mapped_reference_sha256']
                or spec['mapped_reference_sha256'] != meta['mapped_reference_sha256']):
            raise ValueError(f'Mapping provenance is invalid: {path}')
    elif spec['mapped_reference_sha256'] is not None:
        raise ValueError(f'Unexpected mapping for an original control: {path}')
    episodes = data['episodes']
    fingerprints = data['initial_qpos_sha256']
    verify_episodes(episodes, seeds)
    if len(fingerprints) != len(seeds):
        raise ValueError(f'Episode evidence does not match the frozen unsupported test: {path}')
    scores = {r['seed']: float(r['success30']) for r in episodes}
    if data['success30'] != sum(scores.values()):
        raise ValueError(f'The stored count disagrees with episode evidence: {path}')
    reused = data.get('zero_replay_source')
    if reused is not None:
        source_arm = reused['run']
        if (task != 'S09' or step != 0 or Path(source_arm).name != source_arm
                or source_arm == run_name or 'archived_initial_qpos_sha256' not in spec):
            raise ValueError(f'Unexpected reused zero-step replay: {path}')
        source = directory/source_arm/stratum/path.name
        receipt = directory.parent/'zero_replay_qualification_s9102.json'
        qualification = json.loads(receipt.read_text())
        proof = qualification['arms'][run_name]
        if (reused['sha256'] != digest(source) or reused['qualification_sha256'] != digest(receipt)
                or proof['source_arm'] != source_arm or proof['target_checkpoint_sha256'] != digest(checkpoint)
                or proof['source_panels'][stratum] != reused['sha256']
                or qualification['registered_protocol_sha256'] != archived_hash
                or proof['source_uniform_sha256'] != digest(directory/source_arm/'uniform'/path.name)
                or proof['target_uniform_sha256'] != digest(directory/run_name/'uniform'/path.name)):
            raise ValueError(f'Zero-step replay provenance changed: {path}')
        borrowed = json.loads(source.read_text())
        source_spec = borrowed['protocol']
        same_contract = {key: value for key, value in spec.items() if key not in ('checkpoint', 'checkpoint_sha256')}
        if (any(source_spec[key] != value for key, value in same_contract.items())
                or source_spec['checkpoint_sha256'] != proof['source_checkpoint_sha256']
                or 'zero_replay_source' in borrowed or borrowed['episodes'] != episodes
                or borrowed['initial_qpos_sha256'] != fingerprints):
            raise ValueError(f'Reused zero-step replay does not match its physical source: {path}')
    result = dict(success30=int(sum(scores.values())), cases=len(seeds),
                  mean_hold_sec=float(np.mean([row['hold_sec'] for row in episodes])),
                  forbidden_count=sum(row['forbidden'] for row in episodes),
                  evaluation_sha256=digest(path), checkpoint_sha256=spec['checkpoint_sha256'])
    if reused is not None:
        result['zero_replay_source'] = reused
    if 's10_cpu_case_file_sha256' in spec:
        from s19_s10_release_history import CASE_FILE_SHA, fingerprints as published_fingerprints
        if (task != 'S10' or spec['s10_cpu_case_file_sha256'] != CASE_FILE_SHA
                or fingerprints != published_fingerprints(seeds)):
            raise ValueError(f'S10 CPU reset fingerprints differ from the release: {path}')
        result['s10_cpu_case_file_sha256'] = CASE_FILE_SHA
    if 'archived_initial_qpos_sha256' in spec:
        if (digest(archived_reset_file(task, stratum)) != spec['archived_initial_qpos_sha256']
                or not 0. <= data['max_archived_qpos_delta'] <= 2e-7):
            raise ValueError(f'CPU resets differ from the historical test cases: {path}')
        result['max_archived_qpos_delta'] = data['max_archived_qpos_delta']
    if spec.get('full_path_audit'):
        if task != 'S10':
            raise ValueError(f'Unexpected whole-path score: {path}')
        result['full_path_success30'] = sum(row['full_path_success30'] for row in episodes)
        result['max_path_penetration_m'] = max(row['max_path_penetration_m'] for row in episodes)
    if diagnostics:
        failures = [row for row in episodes if not row['success30']]
        result['failure_diagnostics'] = dict(
            zero_hold=sum(row['hold_sec'] == 0 for row in failures),
            invalid_final=sum(not row['final_valid'] for row in failures),
            forbidden=sum(row['forbidden'] for row in failures),
            max_residual_rms_rad=max(row['residual_rms_rad'] for row in episodes),
            failed_duration_sec=[min(row['duration_sec'] for row in failures),
                                 max(row['duration_sec'] for row in failures)] if failures else None,
            succeeded15=sum(row['success15'] for row in episodes))
        if task == 'S09':
            selected = {}
            for row in episodes:
                group = selected.setdefault(row['selected_reference'],dict(cases=0,success30=0,zero_hold=0))
                group['cases'] += 1
                group['success30'] += int(row['success30'])
                group['zero_hold'] += int(row['hold_sec'] == 0)
            result['selected_reference_counts'] = selected
    identity = dict(training_seed=config['seed'], model_sha256=config['model_sha256'],
                    reference_sha256=config['reference_sha256'],
                    selection_sha256=config.get('selection_sha256'),
                    mapped_reference_sha256=spec['mapped_reference_sha256'],
                    training_backend=config['backend'], evaluation_backend=spec['evaluation_backend'])
    return result, fingerprints, scores, identity


def case_curve_contrast(steps, seeds, mapped, control):
    steps = np.asarray(steps)
    scores = [np.asarray([[arm[step][seed] for seed in seeds] for step in steps])
              for arm in (mapped, control)]
    areas = [np.trapezoid(values, steps, axis=0)/steps[-1] for values in scores]

    def compare(values):
        a, b = (dict(zip(seeds, row.tolist(), strict=True)) for row in values)
        return paired(a, b)

    return dict(auc=compare(areas),
                auc_above_initial=compare([area-values[0] for area, values in zip(areas,scores,strict=True)]),
                terminal_gain_above_initial=compare([values[-1]-values[0] for values in scores]))


def fixed_direction_summary(panels, runs, steps, threshold):
    tensors, curves = {}, {}
    steps = np.asarray(steps)
    for arm in runs:
        if any(tuple(panels[direction][arm]) != tuple(steps) for direction in DIRECTIONS):
            continue
        traces = np.asarray([[list(panels[direction][arm][step].values()) for step in steps]
                             for direction in DIRECTIONS])
        tensors[arm] = traces
        rates = traces.mean(axis=(0, 2))
        curve = convergence(steps, rates, threshold)
        onset = curve['first_confirmed_step']
        curve['threshold_confirmed_at'] = int(steps[np.searchsorted(steps, onset)+1]) if onset is not None else None
        curve['successes'] = traces.sum(axis=(0, 2)).astype(int).tolist()
        curve['counts_by_direction'] = dict(zip(DIRECTIONS, traces.sum(axis=2).astype(int).tolist(), strict=True))
        curves[arm] = curve
    contrasts = {}
    for control in runs[1:]:
        if runs[0] not in tensors or control not in tensors:
            continue
        delta = tensors[runs[0]]-tensors[control]
        area = np.trapezoid(delta, steps, axis=1)/steps[-1]
        # Hold the four selected directions fixed and resample paired resets within each.
        rng = np.random.default_rng(9410)
        n_directions, _, n_cases = delta.shape
        direction = np.arange(n_directions)[:, None, None]
        samples = rng.integers(n_cases, size=(n_directions, 10_000, n_cases))
        effects = dict(initial=delta[:, 0], terminal=delta[:, -1], auc=area,
                       auc_above_initial=area-delta[:, 0],
                       terminal_gain_above_initial=delta[:, -1]-delta[:, 0])
        contrasts[control] = {
            key: dict(net_difference=float(values.mean()),
                      by_direction=dict(zip(DIRECTIONS, values.mean(axis=1).tolist(), strict=True)),
                      stratified_case_bootstrap_95=np.quantile(values[direction, samples].mean(axis=(0, 2)),
                                                               [.025, .975]).tolist())
            for key, values in effects.items()
        }
        contrasts[control]['terminal'].update(gained=int((delta[:, -1] > 0).sum()),
                                              lost=int((delta[:, -1] < 0).sum()))
    return dict(strata=DIRECTIONS, cases_per_stratum=32, weighting='equal_weight_per_direction',
                steps=steps.tolist(), curves=curves, mapped_vs_controls=contrasts)


def audit(directory, task, runs, selected, steps=STEPS, *, include_learning_contrasts=False, allow_partial=False,
          pool_directions=False):
    path = ROOT/task/'protocol.json'
    archived = json.loads(path.read_text())
    archived_hash = digest(path)
    strata = archived['test_strata'] if task == 'S09' else {'aligned': archived['test']}
    if len(runs) < 2 or len(set(runs)) != len(runs) or set(selected).difference(strata):
        raise ValueError('Supply separate paired runs and frozen evaluation strata')
    if pool_directions:
        if task != 'S09' or not set(DIRECTIONS).issubset(selected):
            raise ValueError('Pooling requires the four fixed S09 direction panels')
        directional_seeds = [seed for direction in DIRECTIONS for seed in
                             range(strata[direction][0], sum(strata[direction]))]
        if any(strata[direction][1] != 32 for direction in DIRECTIONS) or len(set(directional_seeds)) != 128:
            raise ValueError('Pooling requires 32 distinct independent resets per direction')
    result = dict(task=task, criterion='success30', archived_protocol_sha256=archived_hash,
                  steps=steps, threshold=.75, arms={}, strata={})
    directional_panels = {}
    committed = 0
    for stratum in selected:
        start, count = strata[stratum]
        seeds = list(range(start, start+count))
        anchor = None
        individual, case_scores = {}, {}
        for arm in runs:
            checkpoints, case_scores[arm] = {}, {}
            for step in steps:
                if allow_partial and not (directory/arm/stratum/f'step_{step:09d}.json').is_file():
                    continue
                record, fingerprints, cases, identity = read_checkpoint(
                    directory, arm, step, task, stratum, seeds, archived_hash, diagnostics=allow_partial)
                if anchor is not None and fingerprints != anchor:
                    raise ValueError(f'Different paired qpos for {arm}/{stratum}/{step}')
                anchor = fingerprints
                arm_identity = result['arms'].setdefault(arm, identity)
                if arm_identity != identity:
                    raise ValueError(f'The arm configuration changed across checkpoints: {arm}')
                checkpoints[step], case_scores[arm][step] = record, cases
            if not checkpoints:
                continue
            committed += len(checkpoints)
            individual[arm] = dict(points=checkpoints)
            observed = list(checkpoints)
            if len(observed) > 1 and observed == list(steps[:len(observed)]):
                rates = np.asarray([point['success30']/count for point in checkpoints.values()])
                curve = convergence(np.asarray(observed), rates, result['threshold'])
                if allow_partial:
                    onset = curve['first_confirmed_step']
                    curve['threshold_confirmed_at'] = observed[observed.index(onset)+1] if onset is not None else None
                individual[arm]['curve'] = curve
                if all('full_path_success30' in point for point in checkpoints.values()):
                    path_rates = np.asarray([point['full_path_success30']/count for point in checkpoints.values()])
                    individual[arm]['full_path_curve'] = convergence(np.asarray(observed), path_rates, result['threshold'])
        common = ('training_seed', 'model_sha256', 'reference_sha256', 'selection_sha256', 'evaluation_backend')
        mapped = runs[0]
        identity = result['arms'].get(mapped)
        if identity is not None and identity['mapped_reference_sha256'] is None:
            raise ValueError('Pass the mapped arm first')
        contrasts, learning = {}, {}
        for arm in runs[1:]:
            matched = [step for step in steps if step in case_scores[mapped] and step in case_scores[arm]]
            if not matched:
                continue
            comparator = result['arms'][arm]
            if any(identity[k] != comparator[k] for k in common):
                raise ValueError(f'Unmatched model, source or training seed: {mapped} vs {arm}')
            contrasts[arm] = {step: paired(case_scores[mapped][step],case_scores[arm][step]) for step in matched}
            if include_learning_contrasts and len(matched) > 1 and matched == list(steps[:len(matched)]):
                learning[arm] = case_curve_contrast(matched,seeds,case_scores[mapped],case_scores[arm])
                if allow_partial:
                    learning[arm]['steps'] = matched
        result['strata'][stratum] = dict(cases=count, curves=individual, mapped_vs_controls=contrasts)
        if include_learning_contrasts:
            result['strata'][stratum]['learning_curve_contrasts'] = learning
        if pool_directions and stratum in DIRECTIONS:
            directional_panels[stratum] = case_scores
    if pool_directions:
        pooled = fixed_direction_summary(directional_panels, runs, steps, result['threshold'])
        pooled['same_training_backend'] = {
            control: result['arms'][runs[0]]['training_backend'] == result['arms'][control]['training_backend']
            for control in pooled['mapped_vs_controls']
        }
        result['fixed_direction_summary'] = pooled
    if allow_partial:
        expected = len(runs)*len(selected)*len(steps)
        result.update(verified_panels=committed, expected_panels=expected, complete=committed==expected)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('S09', 'S10'), required=True)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--mapped', required=True)
    parser.add_argument('--controls', nargs='+', required=True)
    parser.add_argument('--strata', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--include-learning-contrasts', action='store_true')
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--pool-directions', action='store_true')
    args = parser.parse_args()
    report = audit(args.evaluation, args.task, [args.mapped, *args.controls], args.strata,
                   include_learning_contrasts=args.include_learning_contrasts, allow_partial=args.allow_partial,
                   pool_directions=args.pool_directions)
    with args.output.open('x') as stream:
        stream.write(json.dumps(report, indent=2)+'\n')
    for stratum, data in report['strata'].items():
        print(stratum, {arm: [p['success30'] for p in curve['points'].values()]
                        for arm, curve in data['curves'].items()}, flush=True)


if __name__ == '__main__':
    main()
