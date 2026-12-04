"""Separate sustained recovery, terminal hold, and quality failures in S17."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from report_orca_suite import bootstrap_interval
from report_s19_ball import digest, read_cases, scores
from report_s19_cube import paired
from run_s19_ball_matrix import REFERENCE
from s17_ball import DT, END_SEC, MAX_FORCE, MAX_PENETRATION, MAX_STRAIN
from s17_formal_control import BASE_STEPS, HELDOUT, PUSH_STEPS, compound_schedule
from probe_s17_ball import save_json


def summarize(episodes, material):
    checks = dict(expired_early=[], numerical_failure=[], terminal_hold_below_3s=[],
                  contact_force_limit=[], penetration_limit=[], strain_limit=[], volume_limit=[],
                  post_release_forbidden_contact=[], quality_failure=[])
    pulses = [dict(start_sec=start*DT, ready=0, applied=0, recovered=0) for start,_,_ in compound_schedule(material)]
    span = round(END_SEC/DT)*DT
    recovered_but_short = []
    for case in episodes:
        seed = case['seed']
        hold = case['terminal_hold_sec']
        full = case['survived'] and abs(case['simulated_sec']-span)<1e-8
        flags = dict(expired_early=not full, numerical_failure=not case['numerical_ok'],
                     terminal_hold_below_3s=hold<3.-1e-8, contact_force_limit=case['peak_force_n']>MAX_FORCE,
                     penetration_limit=case['peak_penetration_m']>MAX_PENETRATION,
                     strain_limit=case['peak_strain']>MAX_STRAIN, volume_limit=case['min_volume_ratio']<=.05,
                     post_release_forbidden_contact=case['post_release_forbidden_force_n']>=.02,
                     quality_failure=not case['full_quality'])
        for flag, present in flags.items():
            if present:
                checks[flag].append(seed)
        if (case['strict_hold'] != (full and not flags['terminal_hold_below_3s'])
                or case['delivery'] != (case['strict_hold'] and case['full_quality'])
                or len(case['events']) != len(pulses)):
            raise ValueError(f'Inconsistent native hold or delivery verdict on seed {seed}')
        for pulse,event in zip(pulses,case['events'],strict=True):
            if not np.isclose(pulse['start_sec'],event['start_sec']):
                raise ValueError('Different pulse times across the archived cases')
            pulse['ready'] += int(event['ready'])
            pulse['applied'] += int(event['applied'])
            pulse['recovered'] += int(event['sustained'])
        recovered = full and case['full_quality'] and all(event['sustained'] for event in case['events'])
        if recovered != case['sustained']:
            raise ValueError(f'Inconsistent native sustained-recovery verdict on seed {seed}')
        if recovered and not case['delivery']:
            recovered_but_short.append(seed)
    values = [row['terminal_hold_sec'] for row in episodes]
    return dict(cases=len(episodes), delivery=sum(row['delivery'] for row in episodes),
                sustained=sum(row['sustained'] for row in episodes),
                terminal_hold_sec=dict(minimum=min(values), median=float(np.median(values)), maximum=max(values)),
                overlapping_failure_counts={k:len(v) for k,v in checks.items()},
                failure_seeds=checks, events=pulses, recovered_but_short=recovered_but_short)


def ordinary_comparison(low_friction, run, material, episodes, protocol_sha256):
    budget = BASE_STEPS if run.name.endswith('_base') else PUSH_STEPS
    evaluation = run.with_name(f'heldout_{run.name}')
    case = evaluation/f'step_{budget:09d}/compound/episodes.json'
    if not case.is_file():
        return None
    low = json.loads((low_friction/'protocol.json').read_text())
    standard = json.loads((evaluation/'protocol.json').read_text())
    mapping = standard['mapping']
    expected = dict(mapping=mapping['mapping'], fit_sha256=mapping['fit_sha256'],
                    parent_sha256=mapping.get('parent_sha256'), ball_worker_sha256=mapping['worker_sha256'],
                    source_protocol_sha256=protocol_sha256,
                    checkpoint_sha256=digest(run/f'step_{budget:09d}/params.pkl'), seeds=list(HELDOUT))
    if (any(low[key] != value for key, value in expected.items()) or mapping['material'] != material
            or standard['seeds'] != expected['seeds'] or 'compound' not in standard['conditions']
            or standard['checkpoint_sha256'][str(budget)] != expected['checkpoint_sha256']):
        raise ValueError(f'Standard and low-friction replay differ in policy or test cases: {run}')
    ordinary = read_cases(case, expected['seeds'])
    for a, b in zip(episodes, ordinary, strict=True):
        if any(a[key] != b[key] for key in ('seed', 'jitter_m', 'preload', 'push_n')) or [
                (e['start_sec'], e['duration_sec'], e['force_world_n']) for e in a['events']] != [
                (e['start_sec'], e['duration_sec'], e['force_world_n']) for e in b['events']]:
            raise ValueError(f'Standard and low-friction episode conditions differ at {run}/{a["seed"]}')
    outcomes = {}
    for metric in ('delivery', 'sustained', 'full_quality'):
        low_scores, standard_scores = scores(episodes, metric), scores(ordinary, metric)
        outcomes[metric] = dict(paired(low_scores, standard_scores), ordinary=int(sum(standard_scores.values())),
                                low_friction=int(sum(low_scores.values())),
                                change_by_case=[int(low_scores[s] - standard_scores[s]) for s in HELDOUT])
    return dict(checkpoint_sha256=expected['checkpoint_sha256'], standard_episodes_sha256=digest(case),
                low_friction_episodes_sha256=digest(low_friction/'episodes.json'), outcomes=outcomes)


def across_repeats(comparisons):
    result = {}
    for stage in ('base', 'adapt'):
        arms = {name: row['outcomes'] for name, row in comparisons.items() if name.endswith(f'_{stage}')}
        for mode in sorted({name.split('_')[0] for name in arms}):
            selected = {name: row for name, row in arms.items() if name.startswith(f'{mode}_')}
            outcomes = {}
            for metric in ('delivery', 'sustained', 'full_quality'):
                rows = [row[metric] for row in selected.values()]
                delta = np.asarray([row['change_by_case'] for row in rows])
                outcomes[metric] = dict(cases=int(delta.size), ordinary=sum(row['ordinary'] for row in rows),
                                        low_friction=sum(row['low_friction'] for row in rows),
                                        mean_change=float(delta.mean()),
                                        crossed_bootstrap_95=bootstrap_interval(delta) if len(rows) > 1 else None)
            result[f'{mode}/{stage}'] = dict(runs=list(selected), outcomes=outcomes)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--panels', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = {}
    protocol_path = REFERENCE/'effective_friction_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    protocol_sha256 = digest(protocol_path)
    for material in ('rigid','soft'):
        old = REFERENCE/material/'heldout_effective_friction'
        archive = {key:summarize(read_cases(old/key/'episodes.json',list(HELDOUT)),material)
                   for key in protocol['cases'][material]}
        mapped, paired_ordinary = {}, {}
        for done in sorted((args.panels/material).glob('*/comparison.json')):
            folder = done.parent
            episodes = read_cases(folder/'episodes.json', list(HELDOUT))
            mapped[folder.name] = summarize(episodes, material)
            if folder.name.endswith(('_base', '_adapt')):
                comparison = ordinary_comparison(folder, args.panels.parent/material/folder.name,
                                                 material, episodes, protocol_sha256)
                if comparison is not None:
                    paired_ordinary[folder.name] = comparison
        result[material] = dict(archived=archive, mapped=mapped, paired_ordinary=paired_ordinary,
                                paired_ordinary_across_repeats=across_repeats(paired_ordinary))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    save_json(temporary, result)
    temporary.replace(args.output)
    print({key:list(value['mapped']) for key,value in result.items()},flush=True)


if __name__ == '__main__':
    main()
