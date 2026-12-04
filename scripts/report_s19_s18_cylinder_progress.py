"""Pair completed S18 cylinder-transfer rollouts from the original and R1 reference banks."""

from math import isfinite
from pathlib import Path

from report_s19_cube import paired
from run_s19_guidance_history import digest, read, save


SUITE = Path(__file__).resolve().parents[1]/'artifacts/orca_benchmark_suite'
HISTORY = SUITE/'S18/F01_learned/dexmv_test_parallel'
OUTPUT = SUITE/'S19/S18'
FIT = SUITE/'S19/S14/map_R1/fit.json'
FEEDBACK = SUITE/'S15/F01_registered/base_residual_s16011/step_000163840/params.pkl'
CAPS = (.01, .04, .08)
PUSH = 9.6


def transfer_conditions(cap):
    return (('nominal', 0., 0.), ('zero_correction', 0., PUSH), ('pushed', cap, PUSH))


def registered_selection(protocol):
    selection = {row['cap']: {method: candidate for method, candidate in row.items() if method != 'cap'}
                 for row in protocol['selection']}
    if set(selection) != set(CAPS) or len(protocol['selection']) != len(CAPS):
        raise ValueError('Cylinder transfer caps differ from the registered .01/.04/.08 rad budgets')
    if any(not choices for choices in selection.values()):
        raise ValueError('Empty candidate selection in a registered transfer budget')
    expected = {(candidate, limit, force) for cap, choices in selection.items() for candidate in choices.values()
                for _, limit, force in transfer_conditions(cap)}
    stored = list(map(tuple, protocol['case_specs']))
    if set(stored) != expected or len(stored) != len(expected):
        raise ValueError('Cylinder transfer cases differ from the frozen candidate selection')
    return selection


def completed_cases(folder, protocol):
    results = {}
    seeds = protocol['seeds']
    specs = list(map(tuple, protocol['case_specs']))
    completion = folder/'complete.json'
    proof = read(completion) if completion.is_file() else None
    for candidate, cap, force in specs:
        path = folder/f'case_{candidate}_{cap:.2f}_{force:g}.json'
        if not path.is_file():
            continue
        bundle = read(path)
        summary, rows = bundle['summary'], bundle['episodes']
        requested = summary['max_requested_rad']
        if ((summary['candidate'], summary['cap'], summary['force']) != (candidate, cap, force)
                or summary['n'] != len(seeds) or not isfinite(requested) or not 0. <= requested <= cap + 1e-7
                or [row['seed'] for row in rows] != seeds):
            raise ValueError(f'Unexpected cylinder-transfer outcomes: {path}')
        successes = {row['seed']: int(row['clean_sustained_post_event_success'] if force else row['success30'])
                     for row in rows}
        if (sum(row['success30'] for row in rows) != summary['nominal']
                or (force and sum(successes.values()) != summary['recovery'])
                or (force and any(successes[row['seed']] and not row['all_pulses_applied'] for row in rows))):
            raise ValueError(f'Invalid timing or success count in {path}')
        results[candidate, cap, force] = dict(scores=successes, decision_sha256=digest(path),
                                              max_requested_rad=requested)
    if proof is not None and (len(results) != len(specs) or proof['cases'] != len(specs)
                              or proof['episodes'] != len(specs)*len(seeds)):
        raise ValueError(f'Invalid cylinder-transfer completion record at {folder}')
    return results, proof is not None


def alignment(original, mapped):
    for key in ('seeds', 'source_sequence', 'model_sha256', 'checkpoint_sha256', 'raw_scale'):
        if original[key] != mapped[key]:
            raise ValueError(f'The two cylinder conditions disagree on {key}')
    if mapped['source_sequence'] != 96 or mapped['seeds'] != list(range(630000, 630008)):
        raise ValueError('The paired study must use the original DexMV cylinder and test seeds')
    fit = read(FIT)
    mapped_reference = digest(FIT.with_name('recovery_reference.npz'))
    if (original['reference_sha256'] != fit['source_sha256']
            or mapped['original_reference_sha256'] != original['reference_sha256']
            or mapped['model_sha256'] != fit['model_sha256']
            or mapped['reference_sha256'] != mapped_reference
            or mapped_reference != fit['methods']['recovery']['ref_sha256']
            or mapped['mapping_fit_sha256'] != digest(FIT)
            or mapped['checkpoint_sha256'] != digest(FEEDBACK)
            or mapped['ball_lock_sha256'] != digest(OUTPUT/'evaluation_lock.json')):
        raise ValueError('The mapped cylinder no longer binds the registered inputs')
    previous, current = (registered_selection(protocol) for protocol in (original, mapped))
    if any(current[cap].keys() != previous[cap].keys() for cap in CAPS):
        raise ValueError('The original and mapped studies use different commands or budgets')
    return previous, current


def main():
    new_folder = OUTPUT/'dexmv_test'
    old_protocol, new_protocol = (read(folder/'protocol.json') for folder in (HISTORY, new_folder))
    old_choices, new_choices = alignment(old_protocol, new_protocol)
    (historical, old_complete), (mapped, new_complete) = (
        completed_cases(folder, proto) for folder, proto in ((HISTORY, old_protocol), (new_folder, new_protocol)))
    pairs = []
    for cap, choices in new_choices.items():
        for method, candidate in choices.items():
            previous = old_choices[cap][method]
            for condition, limit, force in transfer_conditions(cap):
                new = mapped.get((candidate, limit, force))
                old = historical.get((previous, limit, force))
                if new is None or old is None:
                    continue
                pairs.append(dict(condition=condition, cap_rad=cap, selector=method,
                                  mapped_candidate=candidate, historical_candidate=previous,
                                  recovery_R1=sum(new['scores'].values()), historical=sum(old['scores'].values()),
                                  paired=paired(new['scores'], old['scores']),
                                  max_requested_rad={"recovery_R1": new['max_requested_rad'],
                                                     "historical": old['max_requested_rad']},
                                  body_sha256={"recovery_R1": new['decision_sha256'], "historical": old['decision_sha256']}))
    save(OUTPUT/'dexmv_paired_progress.json', dict(
        mapped_cases=len(mapped), expected_mapped_cases=len(new_protocol['case_specs']),
        historical_cases=len(historical), seeds=new_protocol['seeds'], pairs=pairs,
        complete=new_complete and old_complete))
    print(f'S18 transfer cases verified: {len(mapped)}/{len(new_protocol["case_specs"])}')


if __name__ == '__main__':
    main()
