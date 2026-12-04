"""Run the remaining frozen S03 controls once ordinary replays have been verified."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from os import EX_TEMPFAIL
import subprocess
from time import sleep

from run_s19_serial_queue import (OUTPUT, ROOT, S03_CONTROLS_ISOLATED_UNIT, S03_NATIVE_NO_SWAP_ENV,
                                  S03_REPLAY_MINIMUM_ENV, S03_ZERO_SWAP_LIMITS, admission_status,
                                  REPLAY_ADMISSION_DIRECTORY, S03_OVERLAP_PEER_CAPS,
                                  s03_completed_by_isolated_workers, s03_zero_swap_budget)
from s19_replay_memory import wait_for_replay_memory


def prerequisites(report, protocol_hash, seeds):
    if (report['evaluation_protocol_sha256'] != protocol_hash
            or set(report['train_seeds']) != set(map(str, seeds))):
        raise ValueError('S03 control prerequisites require the frozen protocol and seed list')
    ordinary, controls = [], []
    for panels in report['train_seeds'].values():
        for scope, panel in panels.items():
            for arm, evidence in panel['arms'].items():
                rows = controls if scope.startswith('mechanism/') or arm.endswith('_zero') else ordinary
                rows.append(evidence['complete'] is True and evidence['committed_cases'] == evidence['expected_cases'])
    if (len(ordinary), len(controls)) != (720, 36):
        raise ValueError('Unexpected S03 ordinary replay or control coverage')
    return sum(ordinary), len(ordinary)


def start_controls(seeds, unit, minimum, cap):
    suite = OUTPUT.parent
    runner = suite/'S17/F01_registered/reproduction/python_cpu'
    log = OUTPUT/'queue_s03_controls_isolated_20261128.log'
    command = ['systemd-run', '--user', '--wait', '--collect', f'--unit={unit}', f'--working-directory={ROOT}',
               f'--property=MemoryMax={cap*1024}', f'--property=MemoryHigh={(cap-96*1024)*1024}',
               '--property=MemorySwapMax=0', '--property=Nice=5', f'--property=StandardOutput=append:{log}',
               f'--property=StandardError=append:{log}', f'--setenv={S03_REPLAY_MINIMUM_ENV}={minimum}',
               f'--setenv={S03_NATIVE_NO_SWAP_ENV}=1', '--', str(runner), str(ROOT/'scripts/run_s19_early_cube.py'),
               '--stage', 'controls-isolated', '--seeds', *map(str, seeds), '--minimum-memory-kib', str(minimum)]
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    suite = OUTPUT.parent
    contract = sha256((suite/'S03/evaluation_protocol.json').read_bytes()).hexdigest()
    seeds = json.loads((suite/'S04/protocol.json').read_text())['training_seeds']
    report = OUTPUT/'cube/s03_verified_progress.json'
    unit = S03_CONTROLS_ISOLATED_UNIT
    reserve, forecast, _ = s03_zero_swap_budget(unit)
    minimum = reserve + forecast
    _, cap = S03_ZERO_SWAP_LIMITS[unit]
    previous = None
    while True:
        verified, expected = prerequisites(json.loads(report.read_text()), contract, seeds)
        if args.audit:
            print(f'S03 ordinary replays {verified}/{expected}, controls require {minimum} KiB, cap {cap} KiB')
            return 0
        if s03_completed_by_isolated_workers():
            print('All S03 ordinary and control reports verified', flush=True)
            return 0
        status = f'{verified}/{expected} ordinary S03 replays verified'
        if status != previous:
            print(status, flush=True)
            previous = status
        if verified == expected:
            wait_for_replay_memory(REPLAY_ADMISSION_DIRECTORY, unit, S03_OVERLAP_PEER_CAPS,
                                   lambda waiting: admission_status(minimum, min_swap_free=0, pressure_limit=.12,
                                       bounded_peers=S03_OVERLAP_PEER_CAPS, waiting_peers=waiting),
                                   'S03 control worker admission')
            code = start_controls(seeds, unit, minimum, cap)
            if code != EX_TEMPFAIL:
                if not code and not s03_completed_by_isolated_workers():
                    raise RuntimeError('S03 controls returned without the expected verified coverage')
                return code
        sleep(30)


if __name__ == '__main__':
    raise SystemExit(main())
