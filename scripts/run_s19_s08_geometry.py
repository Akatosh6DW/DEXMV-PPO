"""Replay the native P01–P03 wrap setups with the frozen S08 remapping rule."""

from argparse import ArgumentParser
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import probe_s08_wrap as historical
from run_s19_s07 import SUITE, freeze, load
from s19_cube_retarget import CANDIDATES, candidate_references, fixed_env
from prepare_hic_orca_object import digest


OUTPUT = SUITE/'S19/S08/geometry'
FIT = SUITE/'S19/S08/map_R1/fit.json'
PHASES = {'P01': SUITE/'S08_wrap_pilot', 'P02': SUITE/'S08_wrap_refined', 'P03': SUITE/'S08_wrap_position'}
SETUPS = ('P01_longitudinal', 'P01_transverse', 'P02_longitudinal', 'P02_transverse',
          'P03_baseline', 'P03_position_only')


def setup(name):
    phase, variant = name.split('_', 1)
    directory = PHASES[phase]
    protocol = load(directory/'protocol.json')
    model = historical.BASE
    model_hash = protocol.get('base_sha256', protocol.get('base_model_sha256'))
    if digest(model) != model_hash:
        raise ValueError(f'Native wrap geometry changed: {phase}')
    if phase == 'P03':
        report = load(directory/'report.json')[variant]
        source = Path(protocol['source']) if variant == 'baseline' else directory/'reference.npz'
        expected = protocol['source_sha256'] if variant == 'baseline' else load(directory/'selection.json')['reference_sha256']
    else:
        source = directory/variant/'reference.npz'
        expected = load(source.parent/'selection.json')['reference_sha256']
        report = load(source.parent/'report.json')
    if digest(source) != expected or [r['seed'] for r in report['tests']] != protocol['test_seeds']:
        raise ValueError(f'Archived reference or reset seeds changed: {source}')
    return source, protocol['test_seeds'], report['tests']


def packet(path):
    with np.load(path, allow_pickle=False) as saved:
        return dict(saved)


def evaluate(setup_name, candidate, fit):
    source, seeds, archive = setup(setup_name)
    directory = OUTPUT/setup_name
    directory.mkdir(parents=True, exist_ok=True)
    original = packet(source)
    # The historical native packets predate the two metadata entries used by
    # the formal policy interface. The controls and reset pose stay identical.
    orientation = original['object_quaternion'][[1, 2, 3, 0]]
    adapted = dict(original, spatial_scale=np.array(1.),
                   object_to_world_rotation=Rotation.from_quat(orientation).as_matrix())
    normalized = directory/'interface_reference.npz'
    np.savez_compressed(normalized, **adapted)
    env = fixed_env('S08', historical.BASE, 'residual', normalized, 'B0_nominal')
    trajectories, _, _ = candidate_references(env, normalized)
    remapped = dict(original, time=np.arange(801)*env.dt,
                    ctrl=np.vstack((original['ctrl'][0], trajectories[candidate])))
    np.savez_compressed(directory/'recovery_reference.npz', **remapped)
    freeze(directory/'protocol.json', dict(setup=setup_name, source_sha256=digest(source),
        model_sha256=digest(historical.BASE), ranking_source_sha256=digest(FIT),
        original_rollout_sha256=digest(Path(historical.__file__)), remapped_reference_sha256=digest(
            directory/'recovery_reference.npz'), candidate=candidate, parameters=list(CANDIDATES[candidate]),
        source_fit_cases=fit['training_rows'], seeds=seeds, duration_sec=40., native_reset='original NumPy reset'))
    model = mujoco.MjModel.from_xml_path(str(historical.BASE))
    if model.neq:
        raise ValueError('Expected the original unassisted grasp model')
    trials = {'original': [], 'recovery': []}
    for method, reference in (('original', original), ('recovery', remapped)):
        for seed in seeds:
            path = directory/method/f'{seed}.json'
            if path.exists():
                row = load(path)
            else:
                row, trace = historical.rollout(model, reference, seed, 40.)
                if not all(np.isfinite(value).all() for value in trace.values()):
                    raise ValueError(f'Nonfinite native wrap replay: {method}/{seed}')
                if not np.isclose(trace['hold'].max(), row['hold_sec']):
                    raise ValueError(f'Native hold calculation disagrees with trace: {method}/{seed}')
                freeze(path, row)
            if row['seed'] != seed:
                raise ValueError(f'Unexpected replay seed: {path}')
            trials[method].append(row)
    for old, replay, new in zip(archive, trials['original'], trials['recovery'], strict=True):
        if old['success30'] != replay['success30']:
            raise ValueError(f'Current simulation does not reproduce archived outcome {setup_name}/{old["seed"]}')
        if replay['reset_penetration_m'] != new['reset_penetration_m']:
            raise ValueError(f'Retargeting changed the native reset: {setup_name}/{old["seed"]}')
    for method, reference in (('original', original), ('recovery', remapped)):
        path = directory/method/'no_hand_contacts.json'
        if not path.exists():
            negative, _ = historical.rollout(model, reference, seeds[0], 8., disable_contacts=True)
            freeze(path, negative)
        if load(path)['final_valid']:
            raise ValueError(f'With collisions disabled the hand cannot hold the cylinder: {path}')
    results = {method: dict(cases=len(rows), successes=sum(row['success30'] for row in rows),
                            reset_penetration_failures=sum(row['reset_penetration_m'] > .001 for row in rows),
                            mean_hold_sec=float(np.mean([row['hold_sec'] for row in rows])))
               for method, rows in trials.items()}
    freeze(directory/'complete.json', results)
    print(setup_name, json.dumps(results), flush=True)
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--setup', choices=SETUPS, nargs='+', default=SETUPS)
    args = parser.parse_args()
    fit = load(FIT)
    if (fit['task'] != 'S08' or fit['source_sha256'] != digest(SUITE/'S08/inputs/reference.npz')
            or fit['model_sha256'] != digest(SUITE/'S08/inputs/model.xml')
            or fit['methods']['recovery']['ref_sha256'] != digest(FIT.with_name('recovery_reference.npz'))):
        raise ValueError('The P03 S08 mapping fit differs from the frozen experiment')
    candidate = fit['methods']['recovery']['by_condition']['B0_nominal']
    results = {name: evaluate(name, candidate, fit) for name in args.setup}
    if set(results) == set(SETUPS):
        freeze(OUTPUT/'complete.json', results)


if __name__ == '__main__':
    main()
