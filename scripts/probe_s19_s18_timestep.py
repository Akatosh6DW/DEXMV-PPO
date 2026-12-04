"""Test whether the S18 soft-ball failure starts with mesh collapse during approach."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

import s18_physics as physics
import s18_study as study
from probe_s19_s18_support import tray_fixture
from run_s19_s18 import HISTORY, OUTPUT, map_protocol, read, write
from s17_ball import CENTER, MAX_STRAIN, STAGES_SEC, fraction, smooth
from s19_s18_worker import MappedWorld


CONTEXTS = ('soft_stiffer', 'soft_low_friction', 'soft_nominal')
SEEDS = (620100, 620101)
TIMESTEPS = (.001, .0005)
CAP = .04
FIT_SEED = 801


def run_case(world, candidate, seed, weights):
    world.prefix(physics.CANDIDATES[candidate], seed, precise=True)
    prefix = world.rows
    final = prefix[-1]
    before = dict(ticks=len(prefix), alive=final['alive'], numerical_ok=final['numerical_ok'],
                  center_z_offset_m=float(final['center'][2]-CENTER[2]),
                  minimum_volume_ratio=min(row['min_volume'] for row in prefix),
                  peak_strain=max(row['strain'] for row in prefix),
                  first_excessive_strain_sec=next((row['time'] for row in prefix
                                                   if row['strain'] > MAX_STRAIN), None),
                  first_small_volume_sec=next((row['time'] for row in prefix
                                              if row['min_volume'] <= .05), None))
    world.suffix(CAP, True)
    while len(world.rows) < physics.END and world.rows[-1]['alive']:
        action = physics.network_action(weights, world.obs())
        world.step(action, precise=True)
    return dict(prefix=before, full=world.result())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT/'timestep_diagnostic.json')
    parser.add_argument('--contexts', nargs='+', choices=CONTEXTS, default=CONTEXTS)
    parser.add_argument('--timesteps', nargs='+', type=float, choices=(*TIMESTEPS, .00025, .000125),
                        default=TIMESTEPS)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--approach-start-sec', type=float)
    parser.add_argument('--approach-end-sec', type=float)
    parser.add_argument('--tray-halfspan-mm', type=float)
    parser.add_argument('--tray-rolling-resistance', action='store_true')
    parser.add_argument('--tray-contact-time-constant-sec', type=float)
    parser.add_argument('--tray-pocket-depth-mm', type=float)
    args = parser.parse_args()
    if any(len(set(values)) != len(values) for values in (args.contexts, args.timesteps, args.seeds)):
        parser.error('Select distinct contexts, timesteps and seeds')
    for _, seeds in study.SPLITS.values():
        if set(args.seeds).intersection(seeds):
            raise ValueError('The diagnostic seeds overlap the registered experiment')
    change_approach = args.approach_start_sec is not None or args.approach_end_sec is not None
    start = STAGES_SEC[0] if args.approach_start_sec is None else args.approach_start_sec
    end = STAGES_SEC[2] if args.approach_end_sec is None else args.approach_end_sec
    if change_approach and not STAGES_SEC[0] <= start < end <= STAGES_SEC[3]:
        parser.error('The wrist approach must have positive duration and end by the original closure endpoint')
    if args.tray_halfspan_mm is not None and not 0 < args.tray_halfspan_mm < float('inf'):
        parser.error('The diagnostic tray halfspan must be positive and finite')
    if (args.tray_contact_time_constant_sec is not None
            and not 0 < args.tray_contact_time_constant_sec < float('inf')):
        parser.error('The diagnostic tray contact time constant must be positive and finite')
    if (args.tray_pocket_depth_mm is not None and
            (args.output == OUTPUT/'timestep_diagnostic.json' or not 0 < args.tray_pocket_depth_mm < float('inf'))):
        parser.error('Specify a separate output and a positive finite tray pocket depth')
    mapping = map_protocol()
    original, old_hash = study.check_freeze(HISTORY/'rankers')
    with patch.object(study, 'STUDY', OUTPUT):
        retargeted, new_hash = study.check_freeze(OUTPUT/'rankers')
    if retargeted['mapping'] != mapping:
        raise ValueError('The stored S18 policy uses a different map')

    variants = {'historical': (HISTORY, original), 'recovery_R1': (OUTPUT, retargeted)}
    policies, candidates = {}, {}
    for name, (directory, lock) in variants.items():
        policies[name] = directory/f'ppo_{FIT_SEED-100}/policy_008192.npz'
        candidates[name] = {row['context']: row['phase'] for row in lock['selections'][str(FIT_SEED)]
                            if row['context'] in args.contexts and row['cap'] == CAP}
    protocol = dict(contexts=list(args.contexts), seeds=list(args.seeds), timesteps=list(args.timesteps), cap=CAP,
                    candidates=candidates, reference_locks={'historical': old_hash, 'recovery_R1': new_hash},
                    policy_sha256={name: study.digest(path) for name, path in policies.items()})
    if args.approach_end_sec is not None:
        protocol['approach_end_sec'] = args.approach_end_sec
    if args.approach_start_sec is not None:
        protocol['approach_start_sec'] = args.approach_start_sec
    if args.tray_halfspan_mm is not None:
        protocol['tray_halfspan_mm'] = args.tray_halfspan_mm
    if args.tray_rolling_resistance:
        protocol['tray_contact_dimension'] = 6
    if args.tray_contact_time_constant_sec is not None:
        protocol['tray_contact_time_constant_sec'] = args.tray_contact_time_constant_sec
    if args.tray_pocket_depth_mm is not None:
        protocol['tray_pocket_depth_mm'] = args.tray_pocket_depth_mm
    payload = read(args.output) if args.output.is_file() else dict(protocol=protocol, results={})
    if payload['protocol'] != protocol:
        raise ValueError('Existing diagnostic uses a different setup')

    for context, timestep, name in product(args.contexts, args.timesteps, variants):
        with (patch.dict(physics.MATERIAL['soft'], {'timestep': timestep}),
              tray_fixture(args.tray_halfspan_mm, args.tray_rolling_resistance,
                           args.tray_contact_time_constant_sec, args.tray_pocket_depth_mm)):
            world = physics.World(context) if name == 'historical' else MappedWorld(context, mapping['mappings'])
        if change_approach:
            times = (np.arange(physics.END*world.sim.substeps)+1)*timestep
            world.sim.approach = smooth(fraction(times, start, end))
        weights = study.policy_weights(policies[name])
        for seed in args.seeds:
            key = f'{context}/{timestep:g}/{name}/{seed}'
            if key in payload['results']:
                continue
            row = run_case(world, candidates[name][context], seed, weights)
            payload['results'][key] = row
            write(args.output, payload)
            print(key, row['prefix'], 'recovered', row['full']['sustained'], flush=True)
    payload['complete'] = True
    write(args.output, payload)


if __name__ == '__main__':
    main()
