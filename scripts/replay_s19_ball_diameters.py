"""Repeat the five archived rigid-ball diameters with the frozen R1 closure rule."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from fcntl import LOCK_EX, flock
import json
from pathlib import Path

import numpy as np

from probe_s17_ball import replay
from replay_s19_ball_pilots import ARCHIVE, SOURCE, quality
from run_s19_ball_matrix import DEFAULT_FIT, REFERENCE
from run_s19_early_cube import wait_for_memory
from run_s19_guidance_history import digest, read, save
from s17_ball import GraspPlan
from s19_ball_worker import make_sim


OUTPUT = REFERENCE.parents[1]/'S19/ball/S17_diameter'
SCREEN = ARCHIVE/'diameter_screen.jsonl'
ROBUST = ARCHIVE/'diameter_robustness.json'
SELECTION = SOURCE.with_name('source_and_selection.json')
DIAMETERS = (.038, .044, .050, .056, .065)
MODES = ('original', 'recovery')
TEST_SEEDS = list(range(300,306))


def shortlisted(rows, outcomes):
    by_diameter = defaultdict(list)
    for index, (geometry, cases) in enumerate(zip(rows, outcomes, strict=True)):
        if len(geometry['spec'][1]) != 4:
            continue
        for case in cases:
            if case['success']:
                fingers = sum(load > .02 for load in case['final_clean_load_n'])
                rank = (-fingers, case['peak_force_n'], geometry['fit']['fit_norm_m'])
                by_diameter[geometry['spec'][0]].append((rank, index, case['preload']))
    return [(index,preload) for diameter in DIAMETERS
            for _,index,preload in sorted(by_diameter[diameter], key=lambda item:item[0])[:14]]


def audited_inputs(fit):
    with SCREEN.open() as stream:
        rows = [json.loads(line) for line in stream]
    robust = read(ROBUST)
    source = read(SOURCE)
    selection = read(SELECTION)
    mapped = read(fit)
    if (mapped['version'] != 'S19-ball-map-1' or mapped['source_sha256'] != digest(SOURCE)
            or selection['base_sha256'] != digest(Path(selection['base_model']))):
        raise ValueError('The original S17 ball scene or video source differs')
    population = Counter(row['spec'][0] for row in rows)
    if population != {diameter:144 for diameter in DIAMETERS}:
        raise ValueError('Expected 144 geometry fits for each original S17 diameter')
    for row in rows:
        if (row['plan']['diameter'] != row['spec'][0] or row['plan']['rotation_deg'] != row['spec'][-1]
                or [(e['seed'],e['push_n'],e['jitter_m'],e['preload']) for e in row['replays']]
                != [(0,0.,0.,p) for p in (.5,1.,1.8)]):
            raise ValueError('The original rigid-ball screen settings differ')
    frozen = {(r['row'],r['preload']):r for r in robust}
    if len(frozen) != 70 or list(frozen) != shortlisted(rows, (r['replays'] for r in rows)):
        raise ValueError('The frozen diameter shortlist differs from the 14-per-diameter ranking')
    for (index,preload), row in frozen.items():
        cases = row['episodes']
        if (row['spec'] != rows[index]['spec'] or row['plan'] != rows[index]['plan']
                or [(e['seed'],e['push_n'],e['jitter_m'],e['preload']) for e in cases]
                != [(s,p,.002,preload) for p in (0.,1.) for s in TEST_SEEDS]):
            raise ValueError('The frozen diameter robustness settings differ')
    chosen = (selection['screen_index'], selection['replay_preload'])
    if chosen not in frozen or frozen[chosen]['plan'] != source:
        raise ValueError('The original 50 mm reference no longer agrees with the screen')
    plan = dict(source_sha256=digest(SOURCE), fit_sha256=digest(fit), screen_sha256=digest(SCREEN),
                shortlist_sha256=digest(ROBUST), selected_case=list(chosen), diameters=DIAMETERS,
                candidates=len(rows), screen_episodes=3*len(rows), frozen_robust_episodes=12*len(frozen),
                mappings={mode:mapped['methods'][mode]['mapping']['rigid_s17'] for mode in MODES})
    return json.loads(json.dumps(plan)), rows, frozen, chosen


def geometry(row):
    return GraspPlan(**{key:np.asarray(value) if isinstance(value,list) else value
                        for key,value in row['plan'].items()})


def native_replays(row, mapping, specs, precision):
    sim = make_sim(geometry(row), {}, mapping)
    result = []
    for source in specs:
        seed, jitter, push, preload = (source[key] for key in ('seed','jitter_m','push_n','preload'))
        episode, _ = replay(sim, seed, jitter=jitter, push=push, preload=preload, precise=precision(seed))
        result.append({k:v.tolist() if isinstance(v,(np.ndarray,np.generic)) else v for k,v in episode.items()})
    return result


def replay_binding(row, specs):
    return dict(protocol_sha256=digest(OUTPUT/'protocol.json'), case=row['spec'],
                settings=[{key:episode[key] for key in ('seed','jitter_m','push_n','preload')} for episode in specs])


def verify_replay(path, binding, specs):
    evidence = read(path)
    if evidence['binding'] != binding or set(evidence['results']) != set(MODES):
        raise ValueError(f'Changed S17 rigid-ball replay settings at {path}')
    for mode, episodes in evidence['results'].items():
        if len(episodes) != len(specs):
            raise ValueError(f'Wrong number of S17 {mode} episodes at {path}')
        for episode, settings in zip(episodes, binding['settings'], strict=True):
            if any(episode[key] != value for key,value in settings.items()) or type(episode['success']) is not bool:
                raise ValueError(f'Wrong S17 {mode} episode or outcome at {path}')
    agreements = sum(a['success']==b['success']
                     for a,b in zip(specs,evidence['results']['original'],strict=True))
    if evidence['archived_original_outcome_matches'] != agreements:
        raise ValueError(f'Wrong S17 archive agreement count at {path}')
    return evidence


def replay_once(path, row, specs, precision, plan, minimum_memory):
    binding = replay_binding(row, specs)
    if path.is_file():
        return verify_replay(path, binding, specs)
    wait_for_memory(minimum_memory, 'S17 diameter replay')
    results = {mode:native_replays(row,plan['mappings'][mode],specs,precision) for mode in MODES}
    agree = sum(a['success']==b['success'] for a,b in zip(specs,results['original'],strict=True))
    evidence = dict(binding=binding, results=results, archived_original_outcome_matches=agree)
    save(path, evidence, freeze=True)
    return evidence


def counts(cases):
    return dict(cases=len(cases), success=sum(e['success'] for e in cases),
                full_quality=sum(quality(e) for e in cases))


def paired_measurement(originals, recoveries):
    pairs = list(zip(originals,recoveries,strict=True))
    measures = dict(original=counts(originals),recovery=counts(recoveries))
    paired = {name:dict(recovery_only=sum(metric(b) and not metric(a) for a,b in pairs),
                        original_only=sum(metric(a) and not metric(b) for a,b in pairs))
              for name,metric in [('success',lambda episode:episode['success']),('full_quality',quality)]}
    return dict(counts=measures,paired=paired)


def screen_measurement(results, preload=None):
    archives, originals, recoveries = [], [], []
    for row,evidence in results:
        for archived,original,recovery in zip(row['replays'],evidence['results']['original'],
                                              evidence['results']['recovery'],strict=True):
            if preload is not None and archived['preload'] != preload:
                continue
            archives.append(archived)
            originals.append(original)
            recoveries.append(recovery)
    summary = paired_measurement(originals,recoveries)
    summary['counts']['archived'] = counts(archives)
    archived_matches = sum(a['success']==b['success'] for a,b in zip(archives,originals,strict=True))
    return dict(summary,archived_original_outcome_matches=archived_matches)


def screen_progress(rows, frozen, chosen):
    folder = OUTPUT/'screen'
    paths = {}
    for path in folder.glob('fit_*.json'):
        index = int(path.stem.removeprefix('fit_'))
        if not 0 <= index < len(rows) or path.stem != f'fit_{index:03d}':
            raise ValueError(f'Unexpected S17 screen replay filename at {path}')
        paths[index] = path
    committed = defaultdict(list)
    recovery_outcomes = []
    for index,path in sorted(paths.items()):
        row = rows[index]
        specs = row['replays']
        evidence = verify_replay(path, replay_binding(row,specs), specs)
        committed[row['spec'][0]].append((row,evidence))
        recovery_outcomes.append(evidence['results']['recovery'])
    by_diameter = {}
    for diameter in DIAMETERS:
        results = committed[diameter]
        by_diameter[diameter] = dict(verified_fits=len(results),expected_fits=144,complete=len(results)==144,
                                     **screen_measurement(results),
                                     by_preload={p:screen_measurement(results,p) for p in (.5,1.,1.8)})
    complete = len(paths)==len(rows)
    result = dict(complete=complete,verified_fits=len(paths),expected_fits=len(rows),by_diameter=by_diameter)
    if complete:
        recovery = shortlisted(rows,recovery_outcomes)
        result.update(recovery_shortlist=recovery, shortlist_overlap=sum(key in frozen for key in recovery),
                      original_selected_in_recovery_shortlist=chosen in recovery)
    result['robustness'] = robustness_progress(rows,frozen,result.get('recovery_shortlist',[]))
    return result


def robustness_specs(frozen, index, preload):
    if (index,preload) in frozen:
        return frozen[index,preload]['episodes']
    return [dict(seed=s,push_n=p,jitter_m=.002,preload=preload,success=None)
            for p in (0.,1.) for s in TEST_SEEDS]


def robustness_path(index, preload):
    return OUTPUT/'robust'/f'fit_{index:03d}_preload_{preload:g}.json'


def summarize_robustness(rows, cohort, verified):
    summaries = {}
    for diameter in DIAMETERS:
        sizes = [key for key in cohort if rows[key[0]]['spec'][0]==diameter]
        matched = [verified[key]['results'] for key in sizes if key in verified]
        outcomes = {}
        for force in (0.,1.):
            original,recovery = ([episode for block in matched for episode in block[mode]
                                 if episode['push_n']==force] for mode in MODES)
            outcomes[force] = paired_measurement(original,recovery)
        summaries[diameter] = dict(verified=len(matched),scheduled=len(sizes),outcomes=outcomes)
    return summaries


def robustness_progress(rows, frozen, recovery):
    scheduled = set(frozen) | set(recovery)
    verified = {}
    for index,preload in scheduled:
        path = robustness_path(index,preload)
        if path.is_file():
            specs = robustness_specs(frozen,index,preload)
            verified[index,preload] = verify_replay(path,replay_binding(rows[index],specs),specs)
    historical = set(frozen).intersection(verified)
    return dict(verified=len(verified),scheduled=len(scheduled),
                historical_shortlist_verified=len(historical),
                historical_outcomes_reproduced=sum(
                    verified[key]['archived_original_outcome_matches'] for key in historical),
                recovery_shortlist_verified=len(set(recovery).intersection(verified)),
                cohorts=dict(historical_shortlist=summarize_robustness(rows,frozen,verified),
                             recovery_shortlist=summarize_robustness(rows,recovery,verified)))


def robust_replay(rows, cohorts, frozen, plan, minimum_memory):
    folder = OUTPUT/'robust'
    folder.mkdir(exist_ok=True)
    result = {}
    for index,preload in cohorts:
        old = frozen.get((index,preload))
        specs = robustness_specs(frozen,index,preload)
        path = robustness_path(index,preload)
        evidence = replay_once(path, rows[index], specs, lambda s:s==300, plan, minimum_memory)
        mode_counts = {mode:{str(push):counts([e for e in exams if e['push_n']==push]) for push in (0.,1.)}
                       for mode,exams in evidence['results'].items()}
        result[f'{index}/{preload:g}'] = dict(diameter_m=rows[index]['spec'][0], counts=mode_counts,
                                             frozen_shortlist=old is not None,
                                             original_matches=(evidence['archived_original_outcome_matches'] if old else None))
    return result


def screen_replays(rows, plan, minimum_memory):
    folder = OUTPUT/'screen'
    folder.mkdir(exist_ok=True)
    staged = {mode:[] for mode in MODES}
    original_matches = 0
    for index,row in enumerate(rows):
        evidence = replay_once(folder/f'fit_{index:03d}.json', row, row['replays'],
                               lambda _:False, plan, minimum_memory)
        for mode in MODES:
            staged[mode].append(evidence['results'][mode])
        original_matches += evidence['archived_original_outcome_matches']
        if (index+1) % 24 == 0:
            print('SCREEN',index+1,'/',len(rows), flush=True)
    by_diameter = {diameter:{mode:counts([e for row,group in zip(rows,staged[mode],strict=True)
                                          if row['spec'][0]==diameter for e in group]) for mode in MODES}
                   for diameter in DIAMETERS}
    return by_diameter, original_matches, shortlisted(rows, staged['recovery'])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, default=DEFAULT_FIT)
    parser.add_argument('--stage', choices=('selected','full'), default='full')
    parser.add_argument('--minimum-memory-kib', type=int, default=5_700_000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audit-only', action='store_true')
    mode.add_argument('--progress', action='store_true', help='Verify committed screen results without replaying them')
    args = parser.parse_args()
    if args.minimum_memory_kib <= 0:
        parser.error('Available memory threshold must be positive')
    plan, rows, frozen, chosen = audited_inputs(args.fit)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save(OUTPUT/'protocol.json', plan, freeze=True)
    print(f"Audited {plan['screen_episodes']} screen and {plan['frozen_robust_episodes']} robustness cases", flush=True)
    if args.audit_only:
        return
    if args.progress:
        progress = screen_progress(rows,frozen,chosen)
        save(OUTPUT/'screen_progress.json', progress)
        print('VERIFIED SCREEN', progress['verified_fits'], '/', progress['expected_fits'], flush=True)
        return
    with (OUTPUT/'.lock').open('a') as lock:
        flock(lock, LOCK_EX)
        selected = robust_replay(rows,[chosen],frozen,plan,args.minimum_memory_kib)
        save(OUTPUT/'selected_result.json',selected)
        if args.stage == 'selected':
            print('Verified selected 50 mm model on all 12 archived cases', flush=True)
            return
        screened, agrees, shortlist = screen_replays(rows,plan,args.minimum_memory_kib)
        combined = list(dict.fromkeys([*frozen,*shortlist]))
        robust = robust_replay(rows,combined,frozen,plan,args.minimum_memory_kib)
        save(OUTPUT/'summary.json',dict(screen=screened, screen_original_outcome_matches=agrees, robust=robust,
                                        recovery_shortlist=[list(key) for key in shortlist],
                                        shortlist_overlap=sum(key in frozen for key in shortlist)))


if __name__ == '__main__':
    main()
