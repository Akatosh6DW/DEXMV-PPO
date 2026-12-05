"""Select an existing S17 soft-ball reference using the preregistered three phase strain limits."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from run_s19_pose_matrix import freeze, load
from s19_ball_recovery_labels import MAPPINGS, MappedWorld, PLAN
from s17_ball import DT, MAX_STRAIN, RETRACT_SEC, STAGES_SEC
from run_s19_guidance_history import digest


SUITE = Path(__file__).resolve().parents[1] / 'artifacts/orca_benchmark_suite'
SOURCE = SUITE / 'S19/ball/S17_map_R1/fit.json'
OUT = SUITE / 'S19/new_20261206/soft_phase_strain'
CANDIDATES = (0,1,2,3,4,7,9)
ENDS = tuple(round(t/DT) for t in (STAGES_SEC[2],RETRACT_SEC,STAGES_SEC[4]))
PHASES = ('approach','closure','withdrawal')


def phase_peaks(rows):
    peaks = {}
    start = 0
    for name,end in zip(PHASES,ENDS,strict=True):
        sample = rows[start:end]
        complete = len(sample) == end-start and all(r['alive'] and r['numerical_ok'] for r in sample)
        peak = max((float(r['strain']) for r in sample),default=None)
        if peak is not None and not np.isfinite(peak):
            raise ValueError('Nonfinite strain in soft-ball phase')
        peaks[name] = dict(complete=bool(complete),peak=peak,qualified=bool(complete and peak <= MAX_STRAIN))
        start = end
    return peaks


def collect(candidate, seeds, directory):
    world = None
    results = []
    for seed in seeds:
        path = directory / f'candidate_{candidate}/seed_{seed}.json'
        if not path.exists():
            if world is None:
                world = MappedWorld('soft_s17',candidate)
            world.start(seed)
            freeze(path,dict(seed=seed,candidate=candidate,control_steps=len(world.rows),
                             phases=phase_peaks(world.rows)))
        row = load(path)
        if row['seed'] != seed or row['candidate'] != candidate:
            raise ValueError(f'Soft-ball phase binding changed: {path}')
        results.append(row)
    usable = all(p['qualified'] for row in results for p in row['phases'].values())
    phase_summary = {}
    for phase in PHASES:
        values = [row['phases'][phase] for row in results]
        phase_summary[phase] = dict(incomplete=sum(not v['complete'] for v in values),
                                    above_limit=sum(v['peak'] is not None and v['peak']>MAX_STRAIN for v in values),
                                    peak=max((v['peak'] for v in values if v['peak'] is not None),default=None))
    return dict(feasible=usable,cases=len(results),control_steps=sum(r['control_steps'] for r in results),
                phases=phase_summary)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs',action='store_true')
    args = parser.parse_args()
    fit = load(SOURCE)
    if (digest(SOURCE) != '06f369fce821fb0fe41297841fbb5f1d6426739e84dd4f4f146b7378ef50f2de'
            or digest(PLAN) != fit['source_sha256'] or tuple(fit['candidates']) != CANDIDATES
            or MAX_STRAIN != .30 or ENDS != (40,83,92)):
        raise ValueError('Soft-ball task or reference fit differs from preregistration')
    scores = dict(zip(CANDIDATES,fit['methods']['recovery']['predictions']['soft_s17'],strict=True))
    selection = range(2743000,2743016)
    validation = range(2743100,2743116)
    source_files = [SOURCE,PLAN,Path(__file__)]
    for filename in ('s17_ball.py','s19_ball_timing.py','s19_ball_recovery_labels.py','s18_physics.py'):
        source_files.append(Path(__file__).with_name(filename))
    freeze(OUT/'protocol.json', dict(candidates=CANDIDATES,selection_seeds=list(selection),
           validation_seeds=list(validation),phase_end_ticks=ENDS,limit=MAX_STRAIN,
           sources_sha256={str(f.relative_to(SUITE.parents[1])):digest(f) for f in source_files}))
    if args.check_inputs:
        print('Soft-ball source, timing, seven candidates and data splits verified.')
        return
    study = {c:collect(c,selection,OUT/'selection') for c in CANDIDATES}
    feasible = [c for c in CANDIDATES if study[c]['feasible']]
    chosen = min(feasible,key=lambda c:(-scores[c],max(v['peak'] for v in study[c]['phases'].values()),c)) if feasible else None
    valid = collect(chosen,validation,OUT/'validation') if chosen is not None else None
    freeze(OUT/'selection.json',dict(candidates=study,recovery_scores=scores,chosen=chosen,
           mapping=MAPPINGS[chosen] if chosen is not None else None,validation=valid,
           qualified_for_training=bool(valid and valid['feasible'])))
    print('Selected candidate',chosen,'independent validation',bool(valid and valid['feasible']),flush=True)


if __name__ == '__main__':
    main()
