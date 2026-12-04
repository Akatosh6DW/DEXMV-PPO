"""Explain final-frame failures in the first saved S03 previews at both budgets."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from report_s19_s03_transfer import CONDITIONS, read_arm
from run_s19_early_cube import ARMS, CUBE, S03, digest, frozen, read, s03_runs


BUDGETS = (163_840, 655_360)
CUBE_CONDITIONS = CONDITIONS[:6]


def inspect_frame(trace, index, row):
    active = trace['active'][index]
    count = int(np.count_nonzero(active))
    if not count or not np.array_equal(active, np.arange(len(active)) < count):
        raise ValueError(f'Invalid active prefix for initial state {row["seed"]}')
    tick = count - 1
    alive = bool(trace['alive'][index, tick])
    if alive and count != len(active):
        raise ValueError('A surviving preview must reach the last tick')
    z, spawn_z = (trace[key][index, tick] for key in ('cube_z', 'spawn_z'))
    thumb = trace['thumb'][index, tick]
    gates = {
        'below_retention_height': z <= spawn_z-np.float32(.01),
        'thumb_contact_missing': thumb <= 0,
        'other_digit_contact_missing': trace['contacts'][index, tick]-thumb < 1,
        'forbidden_contact': trace['forbidden'][index, tick] > 0,
        'support_not_retracted': trace['released'][index, tick] <= 0,
    }
    if alive:
        failed = [name for name, flag in gates.items() if flag]
        diagnosis = '+'.join(failed) if failed else 'valid'
    else:
        diagnosis = 'terminated_after_drop' if z < spawn_z-np.float32(.055) else 'terminated_other'
    final_valid = bool(trace['alive'][index, -1] and trace['hold'][index, -1] > 0)
    if final_valid != row['final_valid'] or (diagnosis == 'valid') != final_valid:
        raise ValueError(f'Preview gates disagree with the frozen final score for {row["seed"]}')
    return dict(last_active_step=tick+1, height_relative_to_spawn_mm=float(z-spawn_z)*1000,
                diagnosis=diagnosis)


def audit_pair(arm, seed, condition, jobs, protocol_hash):
    root = CUBE/f's{seed}'
    directories = {budget: root/suffix for name, suffix, budget, conditions, extra in s03_runs(jobs, seed)
                   if name == arm and not extra and condition in conditions}
    resets, previews = [], []
    for budget in BUDGETS:
        directory = directories[budget]
        job = jobs[ARMS[arm], seed, condition, budget]
        _, qpos, weight = read_arm(directory, job, protocol_hash, run=root/arm)
        if len(qpos) != job['eval_count']:
            raise ValueError(f'Incomplete S03 panel for {seed}/{condition}/{budget}')
        evidence = directory/f'{condition}_{budget}_{job["eval_start"]}'/'evaluation'
        archive = evidence/'preview_trajectories.npz'
        rows = read(evidence/'episodes.json')[:4]
        with np.load(archive, allow_pickle=False) as trace:
            if trace['active'].shape != (len(rows), 800) or len(rows) != 4:
                raise ValueError(f'Unexpected first-block preview extent: {archive}')
            cases = {row['seed']: dict(strict=row['clean_success30'], held_30=row['longest_hold_sec'] >= 30,
                                       final_valid=row['final_valid'], **inspect_frame(trace, i, row))
                     for i, row in enumerate(rows)}
        previews.append(dict(weight_sha256=weight, preview_sha256=digest(archive), cases=cases))
        resets.append(qpos)
    if resets[0] != resets[1] or previews[0]['cases'].keys() != previews[1]['cases'].keys():
        raise ValueError(f'Unmatched paired S03 starting states for {seed}/{condition}')
    return previews


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, nargs='+', required=True)
    parser.add_argument('--arm', choices=tuple(ARMS), default='guided')
    parser.add_argument('--condition', nargs='+', choices=CUBE_CONDITIONS, default=CUBE_CONDITIONS)
    args = parser.parse_args()
    if len(args.seed) != len(set(args.seed)) or len(args.condition) != len(set(args.condition)):
        parser.error('Training seeds and conditions must be distinct')
    _, jobs, study = frozen()
    if not set(args.seed) <= set(study['training_seeds']):
        parser.error('Training seed not in the frozen protocol')
    protocol_hash = digest(S03/'evaluation_protocol.json')
    results = {}
    for condition in args.condition:
        panels, later_failed, lost, recovered = {}, Counter(), Counter(), Counter()
        for seed in args.seed:
            earlier, later = audit_pair(args.arm, seed, condition, jobs, protocol_hash)
            for case, first in earlier['cases'].items():
                last = later['cases'][case]
                if last['held_30'] and not last['final_valid']:
                    later_failed[last['diagnosis']] += 1
                    if first['strict']:
                        lost[last['diagnosis']] += 1
                if first['held_30'] and not first['final_valid'] and last['strict']:
                    recovered[first['diagnosis']] += 1
            panels[seed] = dict(zip(BUDGETS, (earlier, later), strict=True))
        summary = dict(matched_first_block_preview_cases=4*len(panels),
                       later_held_30_final_frame_failed=dict(later_failed),
                       preview_losses_from_earlier_strict_success=dict(lost),
                       preview_gains_from_earlier_invalid_final_frame=dict(recovered))
        print(condition, json.dumps(summary))
        results[condition] = dict(summary=summary, training_seeds=panels)
    payload = dict(evaluation_protocol_sha256=protocol_hash, arm=args.arm, budgets=BUDGETS,
                   scope='first four archived preview trajectories per complete panel', conditions=results)
    args.output.write_text(json.dumps(payload, indent=2)+'\n')


if __name__ == '__main__':
    main()
