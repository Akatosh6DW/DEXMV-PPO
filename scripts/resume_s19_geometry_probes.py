"""Re-evaluate the three published zero-step geometry probes with their frozen S19 reference fits."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_s19_shape_studies as study
from run_s19_guidance_history import save


BINDINGS = {'C01_cuboid_zero': {'run_config.json': '67a9855b0e8e27520b6280f8324b1fe61d63274691f3a8de9b9be2e9bde49b8c',
                     'step_000000000/episodes.json': '3a669d3589cb92e3fecc7146e9113f3c1be616c218bbe59916431f89dd960162',
                     'step_000000000/initial_states.npz': 'fcb4217e2fcd07ee713284cc095376a2df74d42231bf6bd29aa723b65ec267dc'},
 'Y02_cylinder_zero_native': {'run_config.json': 'f5d4c3d615ca052710f46150f54ab6be6b9a152810e3515c0f21e778f419f1f3',
                              'step_000000000/episodes.json': '08dc0920d45b664587450d8721e90635a4108866ff7ec34c96f0d24956f4a73e',
                              'step_000000000/initial_states.npz': 'cb841fc8c672a8efa4912183e4f46d3b4101d37610cca48bd165966801fc33e2'},
 'Y03_cylinder_transfer': {'run_config.json': 'd4cd96c26a7cff5abc0e6bb03f5c9ebc77f02b7ca83fca21d875ceba4c78874b',
                           'step_000000000/episodes.json': '4b664a540dfd43f37f64cdffd4edd2112d2fd73400decce8882206f9a5d03fdd',
                           'step_000000000/initial_states.npz': 'cb841fc8c672a8efa4912183e4f46d3b4101d37610cca48bd165966801fc33e2'}}
FIT = {'cuboid': '6a32e618a233d3a01c6e414b66626c0eb7e5bee643a9078aa4182daf06d84e20',
 'cylinder': 'ff9d0902c5442f1e9938086e218455532d47fb4269948d349658276759f4d725'}
TRANSFER = {'cube/map_R1/recovery_reference.npz': '80261cf060a829f1da8d2dc624dd81d9021cc7177d618866d0a39b4607288a39',
 'cube/s21001/recovery_R1/run_config.json': '34980a396430a1c4c115811c086b238ed21c9b72fda1f264fbcb35496647045d',
 'cube/s21001/recovery_R1/step_000163840/params.pkl': 'a63224e888171878bdb9abf08845936a4311e4b71fa63a6e2aa84bfd77c6cc29'}
ORIGINAL = study.PILOT_RUNS/'original'


def checked(path, expected):
    actual = study.digest(path)
    if actual != expected:
        raise ValueError(f'Published geometry input changed at {path}')
    return actual


def run(output, only_check, minimum):
    records = {}
    for name in study.PROBES:
        archive = ORIGINAL/name
        stage = Path('step_000000000')
        cfg = study.load(archive/'run_config.json')
        model, reference = Path(cfg['model']), Path(cfg['reference'])
        for rel, expected in BINDINGS[name].items():
            checked(archive/rel, expected)
        checked(study.SOURCE_MODEL,cfg['source_model_sha256'])
        checked(model,cfg['model_sha256'])
        checked(reference,cfg['reference_sha256'])
        old = study.load(archive/stage/'episodes.json')
        frozen = study.PILOT_RUNS/cfg['shape']/'map_R1/fit.json'
        checked(frozen,FIT[cfg['shape']])
        mapping = study.load(frozen)
        if (mapping['model_sha256'],mapping['source_sha256']) != (cfg['source_model_sha256'],cfg['reference_sha256']):
            raise ValueError(f'Geometry fit differs at {name}')
        mapped = frozen.with_name('recovery_reference.npz')
        checked(mapped,mapping['methods']['recovery']['ref_sha256'])
        if name == study.PROBES[-1]:
            checked(Path(cfg['checkpoint']),cfg['checkpoint_sha256'])
            for rel, expected in TRANSFER.items():
                checked(study.S19/rel, expected)
        if only_check:
            print(name, 'scene, reference, fit, initial states and recorded parameters verified', flush=True)
            continue
        arms = {}
        for arm, motion in (('original',reference),('recovery_R1',mapped)):
            study.wait_for_memory(minimum, f'{name}/{arm} native probe')
            destination = output/name/arm
            destination.parent.mkdir(parents=True, exist_ok=True)
            with patch.object(study,'PILOT',ORIGINAL):
                study.probe(name,motion,destination,arm)
            actual = study.load(destination/'run_config.json')
            episodes = study.load(destination/stage/'episodes.json')
            if (actual['source_model_sha256'] != cfg['source_model_sha256'] or actual['model_sha256'] != cfg['model_sha256']
                    or actual['reference_sha256'] != study.digest(motion) or actual['backend'] != 'cpu'
                    or actual['steps'] != 0 or any(actual[key] != cfg[key] for key in
                        ('seed', 'method', 'shape', 'eval_start', 'eval_count', 'push_force'))
                    or [r['seed'] for r in episodes] != [r['seed'] for r in old]):
                raise ValueError(f'Registration differs at {destination}')
            with np.load(archive/stage/'initial_states.npz') as parent, np.load(destination/stage/'initial_states.npz') as child:
                np.testing.assert_array_equal(child['seeds'],parent['seeds'])
                np.testing.assert_allclose(child['qpos'],parent['qpos'],rtol=0,atol=1e-7)
                difference = float(np.max(np.abs(child['qpos']-parent['qpos'])))
            if arm == 'original' and episodes != old:
                raise ValueError(f'Original geometry episodes differ at {name}')
            if name == study.PROBES[-1]:
                expected_actor = cfg['checkpoint_sha256'] if arm == 'original' else TRANSFER['cube/s21001/recovery_R1/step_000163840/params.pkl']
                if actual['checkpoint_sha256'] != expected_actor:
                    raise ValueError('Transferred actor differs from the published checkpoint')
            arms[arm] = dict(cases=len(episodes), success30=sum(row['success30'] for row in episodes),
                             forbidden_count=sum(row['forbidden'] for row in episodes),
                             reference_sha256=study.digest(motion), episodes_sha256=study.digest(destination/stage/'episodes.json'),
                             initial_states_sha256=study.digest(destination/stage/'initial_states.npz'),
                             max_abs_reset_delta=difference, checkpoint_sha256=actual.get('checkpoint_sha256'))
        records[name] = arms
        save(output/'paired_probes.json', records)
        print(name, arms['original']['success30'], arms['recovery_R1']['success30'], 'of', len(old), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-inputs', action='store_true')
    parser.add_argument('--minimum-memory-kib', type=int, default=6_000_000)
    args = parser.parse_args()
    if args.minimum_memory_kib < 1:
        parser.error('Positive memory threshold required')
    run(args.output,args.check_inputs,args.minimum_memory_kib)
