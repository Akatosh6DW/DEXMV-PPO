"""Run the registered S17 curriculum and early studies in bounded workers."""

from argparse import ArgumentParser
from json import loads
from os import EX_TEMPFAIL, killpg
from pathlib import Path
from shutil import disk_usage
from signal import SIGKILL, SIGTERM
from subprocess import Popen, TimeoutExpired, run
import sys
from time import monotonic, sleep

RUNTIME = Path(__file__).resolve().with_name('runtime')
sys.path[:0] = [str(RUNTIME), str(RUNTIME.parents[4]/'scripts')]

import schedule
from s19_replay_memory import replay_pressure
from staged_s05_overlap import BALL_CURRICULUM_PEERS, admission, populated


S17 = schedule.OUTPUT/'ball/S17_repeats'
FIT = S17.parent/'S17_map_R1/fit.json'
RUNNER = schedule.OUTPUT.parent/'S17/F01_registered/reproduction/python_cpu'
WORKER_UNITS = {'train': 'dexmv-s19-s17-curriculum-train.service',
                'evaluate': 'dexmv-s19-s17-curriculum-eval.service',
                'legacy': 'dexmv-s19-s17-curriculum-train.service'}
SOFT_LIMITS = {'train': 1312, 'evaluate': 448, 'legacy': 1312}
EVALUATION_WORKERS = 4
LEGACY_QUEUES = {'train': 's19-s17-soft-matched-handoff.service',
                 'evaluate': 's19-s17-soft-heldout-queue.service'}
LEGACY_WORKERS = {'train': 'dexmv-s19-s17-soft-matched-isolated.service',
                  'evaluate': 'dexmv-s19-s17-soft-heldout.service'}
SERIAL = 'dexmv-s19-ball-matrix.service'
DESKTOP_KIB = 2304*1024
PEERS = {'dexmv-s19-s15-early-repeat.service': 1536*1024**2,
         'dexmv-s19-s16-compact-nominal.service': 704*1024**2}
DEVELOPMENT = S17.with_name('S17_development')
LEGACY_STUDIES = (('ablation_', ('--ablations',)), ('', ()))
LEGACY_DISK_RESERVE = 1024**3


def checkpoints():
    for repeat in range(3):
        for material in ('soft', 'rigid'):
            for series in ('course', 'matched'):
                for phase in range(3):
                    for arm in ('original', 'recovery'):
                        yield repeat, material, series, S17/material/f'{arm}_{series}_s{repeat}_p{phase}'


def legacy_work():
    for prefix, flags in LEGACY_STUDIES:
        try:
            plan = loads((DEVELOPMENT/f'{prefix}protocol.json').read_text())
            progress = loads((DEVELOPMENT/f'{prefix}progress.json').read_text())
        except FileNotFoundError:
            progress = None
        if progress is not None:
            jobs = {job for group in plan['groups'].values() for job in group}
            if (progress['expected'] == progress['complete'] == len(jobs)
                    and set(progress['curves']) == jobs
                    and all((DEVELOPMENT/job/'summary.json').is_file() for job in jobs)):
                continue
        return (prefix.rstrip('_') or 'legacy', ['scripts/run_s19_ball_development.py',
                '--fit', FIT, '--minimum-memory-kib', str(DESKTOP_KIB), *flags])
    return None


def work(mode):
    if mode == 'legacy':
        return legacy_work()
    first_soft_seed_in_progress = populated(LEGACY_QUEUES[mode]) or populated(LEGACY_WORKERS[mode])
    for repeat, material, series, checkpoint in checkpoints():
        if first_soft_seed_in_progress and repeat == 0 and material == 'soft':
            continue
        if mode == 'train':
            if (checkpoint/'summary.json').is_file():
                continue
            return (f'{material} {series} seed {repeat}', ['scripts/run_s19_ball_matrix.py',
                '--fit', FIT, '--output', S17, '--repeats', str(repeat), '--materials', material,
                '--stage', series, '--course-maps', 'original', 'recovery', '--only', 'original',
                'recovery', '--workers', '2', '--eval-workers', '1', '--retry-interrupted'])
        heldout = checkpoint.with_name('heldout_'+checkpoint.name)
        if (checkpoint/'summary.json').is_file() and not (heldout/'complete.json').is_file():
            return (f'{material} {checkpoint.name}', ['scripts/evaluate_s19_ball.py', '--run', checkpoint,
                '--output', heldout, '--steps', '0', '10240', '20480', '--conditions', 'nominal',
                '--workers', str(EVALUATION_WORKERS), '--resume'])
    return None


def finished(mode):
    if mode == 'legacy':
        return legacy_work() is None
    if mode == 'train':
        return all((checkpoint/'summary.json').is_file() for _, _, _, checkpoint in checkpoints())
    return all((checkpoint.with_name('heldout_'+checkpoint.name)/'complete.json').is_file()
               for _, _, _, checkpoint in checkpoints())


def run_bounded(command, limit, *, disk_reserve=0):
    worker = Popen([RUNNER, '-B', *command], cwd=schedule.ROOT, start_new_session=True)
    pressure_since = None
    try:
        while worker.poll() is None:
            available, pressure, nonfile, current, clean = schedule.sample()
            pressure_since, must_yield = replay_pressure(
                available, pressure, max(nonfile, current-clean), pressure_since, monotonic(),
                reserve_kib=DESKTOP_KIB, headroom_kib=256*1024, cap_bytes=limit*1024**2,
                low_headroom_pressure=.12)
            if must_yield:
                print(f'S17 returning its allocation at {available=} {pressure=} {current=}', flush=True)
                return EX_TEMPFAIL
            if disk_reserve and disk_usage(DEVELOPMENT).free < disk_reserve:
                print('S17 returning its allocation to preserve space for checkpoints', flush=True)
                return EX_TEMPFAIL
            sleep(1)
        return worker.returncode
    finally:
        if worker.poll() is None:
            killpg(worker.pid, SIGTERM)
            try:
                worker.wait(timeout=8)
            except TimeoutExpired:
                killpg(worker.pid, SIGKILL)
                worker.wait()
        group = schedule.PARENT_GROUP
        for name in ('memory.peak', 'memory.swap.current', 'memory.events'):
            print(name, (group/name).read_text().strip(), flush=True)


def worker(mode):
    unit = WORKER_UNITS[mode]
    cap = BALL_CURRICULUM_PEERS[unit]//1024**2
    group = schedule.PARENT_GROUP
    if (group.name != unit or int((group/'memory.max').read_text()) != cap*1024**2
            or (group/'memory.swap.max').read_text().strip() != '0'):
        raise RuntimeError('Expected the dedicated zero-swap S17 curriculum allocation')
    ready, status = admission(cap, DESKTOP_KIB, PEERS)
    if populated(SERIAL) or not ready:
        print(status, flush=True)
        return EX_TEMPFAIL
    task = work(mode)
    if task is None:
        return 0
    label, command = task
    print('START', label, status, flush=True)
    code = run_bounded(command, cap, disk_reserve=LEGACY_DISK_RESERVE if mode == 'legacy' else 0)
    if not code and mode == 'evaluate':
        code = run([RUNNER, '-B', 'scripts/report_s19_ball_curriculum.py', '--root', S17,
                    '--output', S17/'curriculum.json'], cwd=schedule.ROOT, check=False).returncode
    return code


def queue(mode):
    unit = WORKER_UNITS[mode]
    cap = BALL_CURRICULUM_PEERS[unit]//1024**2
    log = S17/f'queue_curriculum_{mode}_overlap_20261204.log'
    last = None
    while not finished(mode) and not populated(SERIAL):
        ready, status = admission(cap, DESKTOP_KIB, PEERS)
        if mode == 'legacy' and disk_usage(DEVELOPMENT).free < LEGACY_DISK_RESERVE:
            ready, status = False, 'waiting for 1 GiB of disk capacity for S17 checkpoints'
        if status != last:
            print(status, flush=True)
            last = status
        if ready and not populated(unit) and work(mode) is not None:
            code = run(['systemd-run', '--user', '--collect', '--wait', '--quiet',
                        f'--unit={unit.removesuffix(".service")}', f'--working-directory={schedule.ROOT}',
                        f'--property=MemoryMax={cap}M', f'--property=MemoryHigh={SOFT_LIMITS[mode]}M',
                        '--property=MemorySwapMax=0', '--property=Nice=5',
                        f'--property=StandardOutput=append:{log}', f'--property=StandardError=append:{log}',
                        '--', sys.executable, '-B', __file__, mode, '--worker'],
                       cwd=schedule.ROOT, check=False).returncode
            if code not in (0, EX_TEMPFAIL):
                return code
        sleep(15)
    return 0


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=WORKER_UNITS)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    raise SystemExit(worker(args.mode) if args.worker else queue(args.mode))
