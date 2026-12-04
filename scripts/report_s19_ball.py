"""Audit and compare ball curves against the registered S17 held-out cases."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from report_s19_cube import convergence, paired
from run_s19_ball_matrix import REFERENCE


OUTCOMES = ('delivery', 'sustained', 'strict_hold', 'full_quality', 'numerical_ok')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_cases(path, seeds):
    episodes = json.loads(path.read_text())
    if [episode['seed'] for episode in episodes] != seeds:
        raise ValueError(f'Nonmatching held-out seeds at {path}')
    for episode in episodes:
        if any(episode[field] not in (True, False) for field in OUTCOMES):
            raise ValueError(f'Invalid binary score at {path}')
    return episodes


def committed_panels(directory, protocol):
    steps, conditions, seeds = (protocol[key] for key in ('steps', 'conditions', 'seeds'))
    expected = {(step, condition) for step in steps for condition in conditions}
    completion = directory/'complete.json'
    proof = json.loads(completion.read_text()) if completion.is_file() else None
    recorded = [json.loads(line) for line in (directory/'metrics.jsonl').read_text().splitlines()]
    rows = {(row['step'], row['condition']): row for row in recorded}
    if (len(expected) != len(steps)*len(conditions) or len(rows) != len(recorded)
            or not rows.keys() <= expected):
        raise ValueError(f'Duplicate or unregistered held-out scores in {directory}')
    if proof is not None and (rows.keys() != expected
            or proof != dict(results=len(rows), episodes=len(rows)*len(seeds))):
        raise ValueError(f'Held-out coverage disagrees with the protocol in {directory}')
    return rows, proof is not None, len(expected)


def checked_panel(directory, row, seeds):
    step, condition = row['step'], row['condition']
    mapped = read_cases(directory/f'step_{step:09d}'/condition/'episodes.json', seeds)
    totals = {outcome: sum(e[outcome] for e in mapped) for outcome in OUTCOMES}
    if row['count'] != len(seeds) or any(row[outcome] != total/len(seeds) for outcome, total in totals.items()):
        raise ValueError(f'Ball scores disagree with episode evidence in {directory} at {step}, {condition}')
    return mapped, totals


def scores(episodes, field):
    return {row['seed']: float(row[field]) for row in episodes}


def curve_by_arm(results, final_step):
    steps = np.asarray(sorted(results))
    if len(steps) < 2 or steps[0] != 0 or steps[-1] != final_step:
        return None
    return {arm: convergence(steps, np.asarray([results[int(step)][arm]/results[int(step)]['cases']
                                               for step in steps]), .75)
            for arm in ('archived', 'mapped')}


def strain_summary(episodes):
    values = np.asarray([episode['peak_strain'] for episode in episodes])
    if not np.isfinite(values).all():
        raise ValueError('Invalid peak strain in held-out episode records')
    return dict(mean=float(values.mean()), p95=float(np.quantile(values, .95)), max=float(values.max()))


def archived_cases(root, sources, arm, step, condition, seeds):
    key = f'{arm}/{step:09d}/{condition}'
    if key not in sources:
        return None
    source = sources[key]
    episodes = root/'heldout'/key/'episodes.json'
    checkpoint = root/arm/f'step_{step:09d}'/'params.pkl'
    if digest(episodes) != source['episodes_sha256'] or digest(checkpoint) != source['checkpoint_sha256']:
        raise ValueError(f'Archived evidence differs from its audited hash: {key}')
    return read_cases(episodes, seeds)


def compare_cases(mapped, archived):
    metrics = {}
    for outcome in OUTCOMES:
        a, b = scores(archived, outcome), scores(mapped, outcome)
        metrics[outcome] = dict(archived=sum(a.values()), mapped=sum(b.values()), **paired(b, a))
    return metrics


def comparison_report(metrics, primary, budget):
    report = dict(metric=primary, steps=metrics[primary],
                  secondary={outcome: {'steps': rows, 'curves': curve_by_arm(rows, budget)}
                             for outcome, rows in metrics.items() if outcome != primary})
    curves = curve_by_arm(metrics[primary], budget)
    if curves is not None:
        report['curves'] = curves
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--repeat', type=int, choices=(0, 1, 2), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-partial', action='store_true', help='Verify only committed held-out panels')
    args = parser.parse_args()
    last = args.evaluation/'complete.json'
    if not last.exists() and not args.allow_partial:
        raise ValueError('New held-out evaluation is incomplete')
    config = json.loads((args.run/'config.json').read_text())
    stage = 'adapt' if config['parent'] else 'base'
    material = config['material']
    baseline = f'residual_s{args.repeat}_{stage}'
    controls = {kind: f'{kind}_s{args.repeat}_{stage}' for kind in ('pure', 'bc')}
    old = REFERENCE/material
    old_config = json.loads((old/baseline/'config.json').read_text())
    for key in ('method', 'material', 'seed', 'steps', 'course', 'incremental', 'interval', 'num_envs'):
        if config[key] != old_config[key]:
            raise ValueError(f'Historical reference does not match the new arm on {key}')
    if digest(args.run/'model.xml') != digest(old/baseline/'model.xml'):
        raise ValueError('The mapped scene differs from the frozen S17 scene')
    for method, arm in controls.items():
        comparator = json.loads((old/arm/'config.json').read_text())
        for key in ('material', 'seed', 'steps', 'course', 'incremental', 'interval', 'num_envs'):
            if config[key] != comparator[key]:
                raise ValueError(f'Archived {arm} differs in protocol field {key}')
        if comparator['method'] != method or digest(old/arm/'model.xml') != digest(old/baseline/'model.xml'):
            raise ValueError(f'Archived {arm} differs in controller or model')
    sources = json.loads((REFERENCE/'analysis/results.json').read_text())['sources'][material]
    protocol = json.loads((args.evaluation/'protocol.json').read_text())
    seeds = json.loads((REFERENCE/'protocol.json').read_text())['heldout']
    if protocol['seeds'] != seeds:
        raise ValueError('The held-out population differs from the registration')
    if protocol['mapping'] != json.loads((args.run/'s19_mapping.json').read_text()):
        raise ValueError('Held-out mapping differs from the trained controller')
    if config.get('parent') and digest(Path(config['parent'])) != protocol['mapping']['parent_sha256']:
        raise ValueError('The frozen base PPO has changed')
    rows, complete, expected_count = committed_panels(args.evaluation, protocol)
    conditions = {}
    for condition in protocol['conditions']:
        field = 'delivery' if condition == 'nominal' else 'sustained'
        by_arm = {arm: {outcome: {} for outcome in OUTCOMES} for arm in (baseline, *controls.values())}
        mapped_trials = {}
        paired_peak_strain = {}
        for step in protocol['steps']:
            new_checkpoint = args.run/f'step_{step:09d}'/'params.pkl'
            if digest(new_checkpoint) != protocol['checkpoint_sha256'][str(step)]:
                raise ValueError(f'New checkpoint changed at step {step}')
            if (step, condition) not in rows:
                continue
            mapped, mapped_trials[step] = checked_panel(args.evaluation, rows[step, condition], seeds)
            if material == 'soft':
                mapped_trials[step]['peak_strain'] = strain_summary(mapped)
            for arm, metrics in by_arm.items():
                archived = archived_cases(old, sources, arm, step, condition, seeds)
                if archived is None:
                    continue
                for outcome, comparison in compare_cases(mapped, archived).items():
                    metrics[outcome][step] = comparison
                if material == 'soft' and arm == baseline:
                    paired_peak_strain[step] = dict(archived=strain_summary(archived),
                        mapped=mapped_trials[step]['peak_strain'])
        item = comparison_report(by_arm[baseline], field, config['steps'])
        item['mapped_trials'] = mapped_trials
        item['archived_comparators'] = {
            method: dict(comparison_report(by_arm[arm], field, config['steps']), run=arm)
            for method, arm in controls.items()
        }
        if paired_peak_strain:
            item['paired_peak_strain'] = paired_peak_strain
        conditions[condition] = item
    result = dict(complete=complete, committed_panels=len(rows), expected_panels=expected_count,
                  material=material, stage=stage, baseline=baseline, seed=config['seed'], cases=len(seeds),
                  archived_control=str(old/baseline), conditions=conditions)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
    for name, value in conditions.items():
        print(name, [(step, row['archived'], row['mapped']) for step, row in value['steps'].items()])


if __name__ == '__main__':
    main()
