"""Advance frozen S15 training stages in a bounded CPU worker."""

from argparse import ArgumentParser
from os import EX_TEMPFAIL
from pathlib import Path
from runpy import run_path
from shutil import disk_usage
from subprocess import run
import sys
from time import sleep

RUNTIME = Path(__file__).resolve().with_name('runtime')
sys.path[:0] = [str(RUNTIME), str(RUNTIME.parents[4]/'scripts')]

import schedule
from s15_first_repeat import base_admission
from staged_s05_overlap import mount_training_ready


UNIT = 'dexmv-s19-s15-early-repeat.service'
QUEUE = 's19-s15-adapt-resume-queue.service'
BASE_QUEUE = 's19-s15-base-resume-queue.service'
OUTPUT = schedule.OUTPUT/'S15'
WORKER = RUNTIME/'s15_first_repeat.py'
SERIAL_S15 = 'dexmv-s19-disturbance-curriculum.service'
LIMIT_MIB = 1536
DISK_RESERVE = 1024**3
STAGES = (
    ('recovery', 'adapt', 's15-adapt'),
    ('residual', 'base', 's15-residual-base'),
    ('residual', 'adapt', 's15-residual-adapt'),
)


def populated(unit):
    group = schedule.PARENT_GROUP.with_name(unit)
    try:
        return 'populated 1' in (group/'cgroup.events').read_text().splitlines()
    except FileNotFoundError:
        return False


def training_work(matrix):
    if not matrix:
        return [(1, arm, stage, (job,)) for arm, stage, job in STAGES]
    return [(repeat, arm, stage, ('s15-stage', '--repeat', str(repeat), '--arm', arm, '--stage', stage))
            for repeat in (1, 2, 3) for arm in ('recovery', 'residual', 'guided', 'ppo')
            for stage in ('base', 'adapt')]


def matrix_summary(repeat, arm, stage):
    return OUTPUT/'repeats'/f'r{repeat}'/arm/stage/'summary.json'


def queued_s15_training_can_start():
    if (not populated(QUEUE) or populated(UNIT) or populated(SERIAL_S15)
            or disk_usage(OUTPUT).free < DISK_RESERVE):
        return False
    pending = next(((repeat, arm, stage) for repeat, arm, stage, _ in training_work(True)
                    if not matrix_summary(repeat, arm, stage).is_file()), None)
    if pending is None:
        return False
    repeat, arm, stage = pending
    if stage == 'adapt' and not matrix_summary(repeat, arm, 'base').is_file():
        return False
    gate = schedule.REPLAY_ADMISSION_DIRECTORY/'admission.lock'
    return base_admission(LIMIT_MIB, gate)[0]


def launch(repeat, arm, stage, worker_args, matrix):
    log = (OUTPUT/f'bounded_r{repeat}_{arm}_{stage}.log' if matrix
           else OUTPUT/f'first_{arm}_{stage}_20261129.log')
    return run([
        'systemd-run', '--user', '--wait', '--collect', f'--unit={UNIT}',
        f'--working-directory={schedule.ROOT}', f'--property=MemoryMax={LIMIT_MIB}M',
        '--property=MemoryHigh=1408M', '--property=MemorySwapMax=0', '--property=Nice=5',
        f'--property=StandardOutput=append:{log}', f'--property=StandardError=append:{log}',
        f'--setenv=PYTHONPATH={RUNTIME}:{schedule.ROOT}/scripts', '--', '/usr/bin/python3', '-B',
        str(WORKER), *worker_args,
    ], cwd=schedule.ROOT, check=False).returncode


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--remaining-training', action='store_true')
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    stages = training_work(args.remaining_training)
    if args.plan:
        for repeat, arm, stage, _ in stages:
            print(repeat, arm, stage, 'present' if matrix_summary(repeat, arm, stage).is_file() else 'pending')
        return
    cube = run_path(str(schedule.OUTPUT/'queue_scripts/s02-half-gain-isolated.py'))
    gate = schedule.REPLAY_ADMISSION_DIRECTORY/'admission.lock'
    for repeat, arm, stage, worker_args in stages:
        result = matrix_summary(repeat, arm, stage)
        previous = None
        while not result.is_file():
            if populated(SERIAL_S15):
                print('The main S15/S16 service has taken over the remaining registered stages', flush=True)
                return
            if stage == 'adapt' and not matrix_summary(repeat, arm, 'base').is_file():
                if not populated(UNIT) and not (arm == 'recovery' and populated(BASE_QUEUE)):
                    raise RuntimeError(f'The registered S15 parent for {arm} is missing')
                ready, status = False, 'waiting for the registered 163,840-step parent'
            elif disk_usage(OUTPUT).free < DISK_RESERVE:
                ready, status = False, 'waiting for disk capacity for stage checkpoints'
            elif populated(UNIT):
                ready, status = False, 'waiting for the active S15 allocation'
            elif cube['queued_repeat_can_start'](schedule.PARENT_GROUP):
                ready, status = False, 'giving the waiting S02 cube worker the next allocation'
            elif mount_training_ready():
                ready, status = False, 'giving the completed S05 mappings the next training allocation'
            else:
                ready, status, _ = base_admission(LIMIT_MIB, gate)
            if status != previous:
                print(repeat, arm, stage, status, flush=True)
                previous = status
            if ready:
                code = launch(repeat, arm, stage, worker_args, args.remaining_training)
                if code == 0 and result.is_file():
                    break
                if code != EX_TEMPFAIL and not (code and populated(UNIT)):
                    raise RuntimeError(f'S15 r{repeat}/{arm}/{stage} exited with {code} before verification')
            sleep(20)
        print(f'S15 r{repeat}/{arm}/{stage} complete', flush=True)


if __name__ == '__main__':
    main()
