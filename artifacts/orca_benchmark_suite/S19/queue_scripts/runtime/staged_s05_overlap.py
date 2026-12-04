"""Run registered historical pad jobs alongside bounded replays."""
from argparse import ArgumentParser
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from json import loads
from os import EX_TEMPFAIL
from pathlib import Path
from shutil import disk_usage
from subprocess import run
import sys
from time import monotonic, sleep

import dispatch
import schedule
from run_s19_serial_queue import S03_COOPERATIVE_CAPS, S03_OVERLAP_PEER_CAPS


LIMIT = 1152
DESKTOP_KIB = 2304 * 1024
LABEL_LIMIT = 896
LABEL_START_DESKTOP_KIB = 2176 * 1024
LABEL_UNIT = 'dexmv-s19-s05-validation-bank.service'
LABEL_QUEUE = 's19-s05-staged-map-queue.service'
MOUNT_UNIT = 'dexmv-s19-s05-mount-training.service'
MOUNT_QUEUE = 's19-s05-mount-training-queue.service'
HISTORICAL_CYLINDER_UNIT = 'dexmv-s19-s06-historical-mapping.service'
HISTORICAL_CYLINDER_QUEUE = 's19-s06-historical-mapping-queue.service'
HISTORICAL_CYLINDER_TRAIN_QUEUE = 's19-s06-historical-training-queue.service'
HISTORICAL_CYLINDER_LIMIT = 1024
HISTORICAL_CYLINDER_TRAIN_LIMIT = 1472
# The registered model previously peaked at 694 MiB during label collection.
HISTORICAL_CYLINDER_COMPACT_LIMIT = 896
HISTORICAL_CYLINDER_POLL_SEC = 6
HISTORICAL_CYLINDER_KEY = '4ea70ccfe801f14f437b9c150a2e554c16b1909d471ca8cff43e206aaca1f072'
HISTORICAL_CYLINDER_OUTPUT = schedule.OUTPUT/'S06/development_history/mapping'/HISTORICAL_CYLINDER_KEY
HISTORICAL_CYLINDER_LOG = HISTORICAL_CYLINDER_OUTPUT.parent.parent/'historical_t02_mapping_guarded_20261203.log'
HISTORICAL_CYLINDER_FIT = HISTORICAL_CYLINDER_OUTPUT/'verified_historical_mapping.json'
HISTORICAL_CYLINDER_FIT_LOG = HISTORICAL_CYLINDER_LOG.with_name('historical_t02_fit_guarded_20261203.log')
HISTORICAL_CYLINDER_COMPARISON = HISTORICAL_CYLINDER_OUTPUT.parent.parent/'T02_residual_probe_retry/comparison.json'
HISTORICAL_CYLINDER_TRAIN_LOG = HISTORICAL_CYLINDER_LOG.with_name('historical_t02_training_guarded_20261203.log')
S12_TRANSFER_UNIT = 'dexmv-s19-s12-batch-probe.service'
S16_WIDE_TRAIN_UNIT = 'dexmv-s19-s16-wide-train-isolated.service'
S16_WIDE_TRAIN_LIMIT = 1856
S09_HELDOUT_UNIT = 'dexmv-s19-s09-heldout-isolated.service'
S09_HELDOUT_LIMIT = 1536
S16_TIMING_UNIT = 'dexmv-s19-s16-native-timing.service'
S16_TIMING_LIMIT = 832
LABEL_PEERS = {'dexmv-s19-s15-early-repeat.service': 1536 * 1024**2,
               'dexmv-s19-s16-compact-nominal.service': 704 * 1024**2}
BALL_CURRICULUM_PEERS = {
    'dexmv-s19-s17-soft-matched-isolated.service': 1408 * 1024**2,
    'dexmv-s19-s17-soft-heldout.service': 512 * 1024**2,
    'dexmv-s19-s17-curriculum-train.service': 1408 * 1024**2,
    'dexmv-s19-s17-curriculum-eval.service': 512 * 1024**2,
}
PEERS = S03_COOPERATIVE_CAPS | S03_OVERLAP_PEER_CAPS | BALL_CURRICULUM_PEERS | {
    LABEL_UNIT: LABEL_LIMIT * 1024**2,
    HISTORICAL_CYLINDER_UNIT: HISTORICAL_CYLINDER_TRAIN_LIMIT * 1024**2,
    S16_WIDE_TRAIN_UNIT: S16_WIDE_TRAIN_LIMIT * 1024**2,
    S09_HELDOUT_UNIT: S09_HELDOUT_LIMIT * 1024**2,
    S16_TIMING_UNIT: S16_TIMING_LIMIT * 1024**2,
}
SCHEDULERS = {'dexmv-s19-serial-queue.service', 'dexmv-s02-repeat-queue.service',
              'dexmv-s03-controls-next.service', 'dexmv-shared-replay-admission.service',
              'dexmv-s12-bounded-panels.service'}


def admission(limit_mib=LIMIT, desktop_kib=DESKTOP_KIB, extra_peers=None, waiting=(), *, after_exit=()):
    """Check current headroom, or forecast a proposed checkpoint handoff."""
    peers = PEERS | (extra_peers or {})
    growth = 0
    released = 0
    for group in schedule.PARENT_GROUP.parent.glob('dexmv*.service'):
        name = group.name
        if name in SCHEDULERS or (group == schedule.PARENT_GROUP and name not in after_exit):
            continue
        try:
            if 'populated 1' not in (group/'cgroup.events').read_text().splitlines():
                continue
            if name not in peers:
                return False, f'Unbudgeted service {name}'
            maximum = int((group/'memory.max').read_text())
            if not 0 < maximum <= peers[name] or (group/'memory.swap.max').read_text().strip() != '0':
                return False, f'Unexpected memory limit for {name}'
            if name in waiting:
                continue
            pages = dict(row.split() for row in (group/'memory.stat').read_text().splitlines())
            resident = sum(int(pages[key]) for key in ('anon', 'shmem', 'kernel'))
            if name in after_exit:
                released += resident//1024
                continue
            growth += (max(0, maximum-resident)+1023)//1024
        except FileNotFoundError:
            return False, f'Waiting for {name} to finish handoff'
    available, pressure = schedule.host_memory()
    required = desktop_kib+limit_mib*1024+growth
    if after_exit:
        projected_available = available+released
        status = f'{projected_available=} {available=} {released=} {required=} {pressure=}'
        return projected_available >= required and pressure < .05, status
    return available >= required and pressure < .05, f'{available=} {required=} {pressure=}'


def registered_staged_mapping():
    return next((work for work in dispatch.registered_work()
                 if work.arm == 'pad-history-labels' and work.reserve == dispatch.calibrated_desktop), None)


def populated(unit):
    events = schedule.PARENT_GROUP.with_name(unit)/'cgroup.events'
    try:
        return 'populated 1' in events.read_text().splitlines()
    except FileNotFoundError:
        return False


def staged_admission(*, after_exit=()):
    ready, status = admission(LABEL_LIMIT, DESKTOP_KIB, LABEL_PEERS, after_exit=after_exit)
    if ready:
        return ready, status
    # Count all remaining growth for peers. The smaller start estimate still
    # keeps the unchanged live 2,304 MiB desktop watchdog in the worker.
    ready, adjusted = admission(LABEL_LIMIT, LABEL_START_DESKTOP_KIB, LABEL_PEERS, after_exit=after_exit)
    return ready, f'{adjusted} label_start_reserve=2176MiB' if ready else status


def s12_checkpoint_handoff_ready():
    """Release the shared slot only after the paired S12 position starts are saved."""
    if not populated(LABEL_QUEUE) or populated(LABEL_UNIT) or registered_staged_mapping() is None:
        return False
    report = schedule.OUTPUT/'S12/verified_holdouts.json'
    try:
        controls = loads(report.read_bytes()).get('position_start_controls', {})
    except FileNotFoundError:
        return False
    if len(controls.get('panels', {})) != 2:
        return False
    return staged_admission(after_exit=(S12_TRANSFER_UNIT,))[0]


def run_staged_mapping(gate):
    from s15_first_repeat import gate_waiters

    work = registered_staged_mapping()
    if work is None:
        return 0
    with gate.open('a') as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            if not gate_waiters(gate, LABEL_PEERS, ())[0]:
                return EX_TEMPFAIL
        # Count each known peer's reserved growth even while sharing its gate.
        for check in range(3):
            allowed, status = staged_admission()
            if not allowed:
                print('S05 validation bank waiting', status, flush=True)
                return EX_TEMPFAIL
            if check < 2:
                sleep(2)
        print('S05 staged mapping admitted', work.mapping, status, flush=True)
        result = schedule.run(work.arm, work.output, work.mapping, desktop_kib=DESKTOP_KIB,
                              bound_mib=LABEL_LIMIT, split_pad_compilation=True)
        if result == 0 and registered_staged_mapping() is not None:
            return EX_TEMPFAIL
        return result


def schedule_staged_mapping():
    log = dispatch.history/'bounded_validation_bank_20261203.log'
    command = ['systemd-run', '--user', '--wait', '--collect', '--quiet',
               f'--unit={LABEL_UNIT.removesuffix(".service")}', f'--working-directory={schedule.ROOT}',
               f'--property=MemoryMax={LABEL_LIMIT}M', '--property=MemoryHigh=848M',
               '--property=MemorySwapMax=0', '--property=Nice=8', f'--property=StandardOutput=append:{log}',
               f'--property=StandardError=append:{log}',
               f'--setenv=PYTHONPATH={Path(__file__).resolve().parent}:{schedule.ROOT}/scripts',
               '--', sys.executable, '-B', __file__, '--validated-labels']
    previous = None
    while registered_staged_mapping() is not None:
        if populated(LABEL_UNIT):
            ready, status = False, 'waiting for the active S05 stage'
        else:
            ready, status = staged_admission()
        if status != previous:
            print('S05 staged mapping queue', status, flush=True)
            previous = status
        if ready:
            result = run(command, cwd=schedule.ROOT, check=False).returncode
            if result not in (0, EX_TEMPFAIL):
                return result
        sleep(30)
    return 0


def mount_training_ready(*, after_exit=()):
    from s15_first_repeat import JOBS, S05_MOUNT_RECIPES, base_admission

    if (not populated(MOUNT_QUEUE) or populated(MOUNT_UNIT)
            or all((dispatch.history/name/'comparison.json').is_file() for name in S05_MOUNT_RECIPES)
            or disk_usage(dispatch.history).free < 1024**3):
        return False
    gate = schedule.REPLAY_ADMISSION_DIRECTORY/'admission.lock'
    return base_admission(JOBS['s05-mount'][0], gate, after_exit=after_exit)[0]


def schedule_mount_training():
    from s15_first_repeat import JOBS, S05_MOUNT_RECIPES, base_admission

    unit = MOUNT_UNIT
    limit_mib, _ = JOBS['s05-mount']
    gate = schedule.REPLAY_ADMISSION_DIRECTORY/'admission.lock'
    log = dispatch.history/'bounded_mount_training_20261203.log'
    command = ['systemd-run', '--user', '--wait', '--collect',
               f'--unit={unit.removesuffix(".service")}', f'--working-directory={schedule.ROOT}',
               f'--property=MemoryMax={limit_mib}M', f'--property=MemoryHigh={limit_mib-128}M',
               '--property=MemorySwapMax=0', '--property=Nice=8', f'--property=StandardOutput=append:{log}',
               f'--property=StandardError=append:{log}', f'--setenv=PYTHONPATH={schedule.ROOT}/scripts',
               '--', sys.executable, '-B',
               str(Path(__file__).with_name('s15_first_repeat.py')), 's05-mount']
    previous = None
    while not all((dispatch.history/name/'comparison.json').is_file() for name in S05_MOUNT_RECIPES):
        if populated('dexmv-s19-shape-transfer-pilots.service'):
            print('The serial historical replay has reached S05', flush=True)
            return 0
        if disk_usage(dispatch.history).free < 1024**3:
            ready, status = False, 'waiting for checkpoint disk space'
        elif populated(unit):
            ready, status = False, 'waiting for the active S05 training allocation'
        else:
            ready, status, _ = base_admission(limit_mib, gate)
        if status != previous:
            print('S05 mount training queue', status, flush=True)
            previous = status
        if ready:
            result = run(command, cwd=schedule.ROOT, check=False).returncode
            if result not in (0, EX_TEMPFAIL):
                return result
        sleep(30)
    return 0


def historical_cylinder_banks_complete():
    return all((HISTORICAL_CYLINDER_OUTPUT/split/'complete.json').is_file() for split in ('train', 'valid'))


def historical_cylinder_admission(limit, *, after_exit=()):
    reserve = LABEL_START_DESKTOP_KIB if limit == HISTORICAL_CYLINDER_COMPACT_LIMIT else DESKTOP_KIB
    return admission(limit, reserve, LABEL_PEERS | {MOUNT_UNIT: 1728*1024**2}, after_exit=after_exit)


def historical_cylinder_complete(phase):
    if phase == 'labels':
        return historical_cylinder_banks_complete()
    if phase == 'fit':
        return HISTORICAL_CYLINDER_FIT.is_file()
    if not HISTORICAL_CYLINDER_COMPARISON.is_file():
        return False
    result = loads(HISTORICAL_CYLINDER_COMPARISON.read_bytes())
    return result['status'] == 'completed' and result['same_development_initial_states'] is True


def historical_cylinder_training_ready(*, after_exit=()):
    if (not populated(HISTORICAL_CYLINDER_TRAIN_QUEUE) or populated(HISTORICAL_CYLINDER_UNIT)
            or not HISTORICAL_CYLINDER_FIT.is_file() or historical_cylinder_complete('training')):
        return False
    return historical_cylinder_admission(HISTORICAL_CYLINDER_TRAIN_LIMIT, after_exit=after_exit)[0]


def schedule_historical_cylinder(phase='labels'):
    allow_compact = phase != 'training'
    last_report = 0.
    output, action = {
        'labels': (HISTORICAL_CYLINDER_LOG, '--historical-cylinder'),
        'fit': (HISTORICAL_CYLINDER_FIT_LOG, '--historical-cylinder-fit'),
        'training': (HISTORICAL_CYLINDER_TRAIN_LOG, '--historical-cylinder-training'),
    }[phase]
    while not historical_cylinder_complete(phase):
        limit = HISTORICAL_CYLINDER_TRAIN_LIMIT if phase == 'training' else HISTORICAL_CYLINDER_LIMIT
        if populated(HISTORICAL_CYLINDER_UNIT):
            ready, status = False, 'waiting for the active S06 mapping worker'
        elif phase == 'training' and not HISTORICAL_CYLINDER_FIT.is_file():
            ready, status = False, 'waiting for the registered S06 fit'
        elif phase == 'fit' and not historical_cylinder_banks_complete() and populated(HISTORICAL_CYLINDER_QUEUE):
            ready, status = False, 'waiting for the S06 label banks to commit'
        else:
            ready, status = historical_cylinder_admission(limit)
            if not ready and allow_compact:
                limit = HISTORICAL_CYLINDER_COMPACT_LIMIT
                ready, status = historical_cylinder_admission(limit)
        if ready or monotonic()-last_report >= 30:
            print(f'S06 historical {phase} queue', status, f'{limit=} MiB', flush=True)
            last_report = monotonic()
        if ready:
            command = ['systemd-run', '--user', '--wait', '--collect',
                       f'--unit={HISTORICAL_CYLINDER_UNIT.removesuffix(".service")}',
                       f'--working-directory={schedule.ROOT}', f'--property=MemoryMax={limit}M',
                       '--property=MemorySwapMax=0', '--property=Nice=8',
                       f'--property=StandardOutput=append:{output}',
                       f'--property=StandardError=append:{output}',
                       f'--setenv=PYTHONPATH={schedule.ROOT}/scripts', '--', sys.executable, '-B',
                       str(Path(__file__).resolve()), action]
            result = run(command, cwd=schedule.ROOT, check=False).returncode
            if result != EX_TEMPFAIL:
                return result if result else int(not historical_cylinder_complete(phase))
            if limit == HISTORICAL_CYLINDER_COMPACT_LIMIT:
                allow_compact = False
        sleep(HISTORICAL_CYLINDER_POLL_SEC)
    return 0


def run_historical_cylinder(phase='labels'):
    group = schedule.PARENT_GROUP
    limit_bytes = int((group/'memory.max').read_text())
    limit = limit_bytes//1024**2
    allowed = ((HISTORICAL_CYLINDER_TRAIN_LIMIT,) if phase == 'training'
               else (HISTORICAL_CYLINDER_LIMIT, HISTORICAL_CYLINDER_COMPACT_LIMIT))
    if (group.name != HISTORICAL_CYLINDER_UNIT or limit not in allowed
            or limit_bytes != limit*1024**2
            or (group/'memory.swap.max').read_text().strip() != '0'):
        raise ValueError('S06 historical replay requires its bounded zero-swap service')
    key = HISTORICAL_CYLINDER_KEY
    inventory = loads((dispatch.history/'pad_history_mapping_reuse_20261128.json').read_bytes())
    if inventory['S06']['bindings'][key]['recipes'] != ['T02_residual_probe_retry']:
        raise ValueError('The registered S06 T02 mapping changed')
    if historical_cylinder_complete(phase):
        return 0
    if phase == 'training':
        fit = loads(HISTORICAL_CYLINDER_FIT.read_bytes())
        fit_hash = sha256((HISTORICAL_CYLINDER_OUTPUT/'fit/fit.json').read_bytes()).hexdigest()
        if (fit['recipes'] != ['T02_residual_probe_retry']
                or fit_hash != fit['fit_sha256']):
            raise ValueError('S06 training requires the verified historical fit')
    for check in range(3):
        ready, status = historical_cylinder_admission(limit)
        print('S06 historical mapping admission', status, flush=True)
        if not ready:
            return EX_TEMPFAIL
        if check < 2:
            sleep(2)
    if phase == 'training':
        return schedule.run('s06-t02-training', dispatch.history, desktop_kib=DESKTOP_KIB, bound_mib=limit)
    return schedule.run('pad-history-labels', dispatch.history, (key, phase == 'labels'),
                        desktop_kib=DESKTOP_KIB, bound_mib=limit, guard_s06=True)


def main():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--validated-labels', action='store_true')
    mode.add_argument('--schedule-staged-mapping', action='store_true')
    mode.add_argument('--schedule-mount-training', action='store_true')
    mode.add_argument('--historical-cylinder', action='store_true')
    mode.add_argument('--historical-cylinder-fit', action='store_true')
    mode.add_argument('--historical-cylinder-training', action='store_true')
    mode.add_argument('--schedule-historical-cylinder', action='store_true')
    mode.add_argument('--schedule-historical-cylinder-fit', action='store_true')
    mode.add_argument('--schedule-historical-cylinder-training', action='store_true')
    args = parser.parse_args()
    if args.schedule_staged_mapping:
        return schedule_staged_mapping()
    if args.schedule_mount_training:
        return schedule_mount_training()
    if args.historical_cylinder:
        return run_historical_cylinder()
    if args.historical_cylinder_fit:
        return run_historical_cylinder('fit')
    if args.historical_cylinder_training:
        return run_historical_cylinder('training')
    if args.schedule_historical_cylinder:
        return schedule_historical_cylinder()
    if args.schedule_historical_cylinder_fit:
        return schedule_historical_cylinder('fit')
    if args.schedule_historical_cylinder_training:
        return schedule_historical_cylinder('training')
    limit = LABEL_LIMIT if args.validated_labels else LIMIT
    group = schedule.PARENT_GROUP
    if (int((group/'memory.max').read_text()) != limit*1024**2
            or (group/'memory.swap.max').read_text().strip() != '0'):
        raise RuntimeError(f'The overlapping S05 job requires a {limit} MiB zero-swap allocation')
    gate = schedule.REPLAY_ADMISSION_DIRECTORY/'admission.lock'
    if args.validated_labels:
        return run_staged_mapping(gate)
    deadline = monotonic()+150
    previous = None
    while monotonic() < deadline:
        with gate.open('a') as lock:
            try:
                flock(lock, LOCK_EX | LOCK_NB)
            except BlockingIOError:
                pass
            else:
                ready, status = admission()
                if status != previous:
                    print(status, flush=True)
                previous = status
                for _ in range(2):
                    if not ready:
                        break
                    sleep(2)
                    ready, status = admission()
                if ready:
                    work = next((job for job in dispatch.registered_work()
                                 if job.arm == 'pad-history-labels'
                                 and job.reserve == dispatch.calibrated_desktop), None)
                    if work is None:
                        return 0
                    print('Starting registered S05 work', work.mapping, status, flush=True)
                    return schedule.run(work.arm, work.output, work.mapping,
                                        desktop_kib=work.reserve, bound_mib=LIMIT)
        sleep(4)
    return EX_TEMPFAIL


if __name__ == '__main__':
    raise SystemExit(main())
