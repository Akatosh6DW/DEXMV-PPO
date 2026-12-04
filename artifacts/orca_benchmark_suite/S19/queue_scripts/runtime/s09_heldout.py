"""Evaluate trained S09 arms on the registered independent reset panels."""

from argparse import ArgumentParser
from json import loads
from os import EX_TEMPFAIL
from pathlib import Path
from subprocess import run
import sys
from time import sleep

import schedule
from s15_first_repeat import run_repeat
from staged_s05_overlap import S09_HELDOUT_LIMIT, S09_HELDOUT_UNIT, admission, populated


PEERS = {'dexmv-s19-s15-early-repeat.service': 1536 * 1024**2,
         'dexmv-s19-s16-compact-nominal.service': 704 * 1024**2}
ROOT = schedule.OUTPUT/'S09/formal'
PROTOCOL = schedule.OUTPUT.parent/'S09/protocol.json'
LIVE_SERIAL = 'dexmv-s19-pose-formal.service'
LOG = ROOT/'heldout_resume_20261204.log'
ARMS = ('recovery_R1', 'original', 'guided', 'ppo')
STEPS = (0, 40960, 81920, 122880, 163840)
DESKTOP_KIB = 2304 * 1024


def pending_panels():
    from run_s19_pose_matrix import run_directory

    protocol = loads(PROTOCOL.read_text())
    seeds = protocol['train_seeds']
    for seed in seeds:
        for stratum in protocol['test_strata']:
            for arm in ARMS:
                path = run_directory('S09', ROOT, seed, arm, seeds[0])
                receipt = ROOT/'train_audit'/f'{arm}_s{seed}.json'
                if not (path/'summary.json').is_file() or not receipt.is_file():
                    continue
                output = ROOT/'heldout'/path.name/stratum
                missing = [step for step in STEPS if not (output/f'step_{step:09d}.json').is_file()]
                if missing:
                    yield path, stratum, missing


def worker():
    group = schedule.PARENT_GROUP
    limit = S09_HELDOUT_LIMIT
    if (group.name != S09_HELDOUT_UNIT or int((group/'memory.max').read_text()) != limit*1024**2
            or (group/'memory.swap.max').read_text().strip() != '0'):
        raise ValueError('Expected the isolated S09 evaluation allocation')
    panel = next(pending_panels(), None)
    if panel:
        path, stratum, pending = panel
        stable = 0
        while stable < 3:
            if populated(LIVE_SERIAL):
                return EX_TEMPFAIL
            ready, status = admission(limit, DESKTOP_KIB, PEERS)
            print(status, flush=True)
            stable = stable+1 if ready else 0
            if stable < 3:
                sleep(3 if ready else 15)
        args = ('scripts/evaluate_s19_pose.py', '--task', 'S09', '--run', str(path),
                '--steps', *map(str, pending), '--strata', stratum, '--output', str(ROOT/'heldout'),
                '--verify-archived-resets')
        result = run_repeat(group, args, limit, resume_base=True)
        if result:
            return result
    return run_repeat(group, ('scripts/run_s19_pose_matrix.py', '--task', 'S09',
                              '--report-only', str(ROOT/'verified_progress.json')), limit, resume_base=True)


def queue():
    previous = None
    while not populated(LIVE_SERIAL):
        if populated(S09_HELDOUT_UNIT):
            sleep(15)
            continue
        panel = next(pending_panels(), None)
        if panel is None:
            return 0
        ready, status = admission(S09_HELDOUT_LIMIT, DESKTOP_KIB, PEERS)
        if status != previous:
            print(panel[0].name, panel[1], panel[2], status, flush=True)
            previous = status
        if not ready:
            sleep(15)
            continue
        result = run(['systemd-run', '--user', '--wait', '--collect', f'--unit={S09_HELDOUT_UNIT}',
                      f'--working-directory={schedule.ROOT}', f'--property=MemoryMax={S09_HELDOUT_LIMIT}M',
                      '--property=MemoryHigh=1408M', '--property=MemorySwapMax=0', '--property=Nice=8',
                      f'--property=StandardOutput=append:{LOG}', f'--property=StandardError=append:{LOG}',
                      f'--setenv=PYTHONPATH={Path(__file__).parent}:{schedule.ROOT}/scripts', '--', sys.executable,
                      '-B', __file__], cwd=schedule.ROOT, check=False).returncode
        if result and result != EX_TEMPFAIL:
            return result
        if result:
            sleep(15)
    return 0


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--queue', action='store_true')
    mode.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    if args.audit:
        for path, stratum, steps in pending_panels():
            print(path.name, stratum, *steps)
        return 0
    return queue() if args.queue else worker()


if __name__ == '__main__':
    raise SystemExit(main())
