"""Resume S19 experiment services one at a time with desktop memory headroom."""

from argparse import ArgumentParser
from datetime import datetime
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
import subprocess
from time import sleep


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'artifacts/orca_benchmark_suite/S19'
ORDER = (
    's03-panels', 's03-remaining-panels', 'cube-matrix', 'ball-matrix',
    'disturbance-curriculum', 's16-push-wide', 's16-open-holdout',
    's12-matched', 's12-guided', 'cap-formal', 's07-formal', 'wrap-exploration',
    'pose-formal', 's09-mapping-ablation', 's09-development-history',
    's14-formal', 'cylinder-matrix', 'shape-transfer-pilots',
    'aero-direct-full', 'early-residual-history',
)
ACTIVE = ['systemctl', '--user', 'list-units', 'dexmv-s19-*.service',
          '--state=running,activating', '--no-legend', '--plain']
MIN_AVAILABLE_KIB = 6*1024**2
DESKTOP_RESERVE_KIB = 3*1024**2
MIN_SWAP_FREE_KIB = 1024**2
DESKTOP_SWAP_RESERVE_KIB = 384*1024
SWAP_ADMISSION_ENV = 'DEXMV_S19_MIN_SWAP_FREE_KIB'
S03_REPLAY_MEMORY_LIMIT = 2_304*1024**2
S03_REPLAY_MINIMUM_ENV = 'DEXMV_S19_S03_REPLAY_MINIMUM_KIB'
S03_NATIVE_NO_SWAP_ENV = 'DEXMV_S19_S03_NATIVE_NO_SWAP'
S03_NATIVE_RESERVE_ENV = 'DEXMV_S19_S03_NATIVE_RESERVE_KIB'
S03_NATIVE_RESERVE_KIB = 2_818_048
S03_CONTROLS_DESKTOP_RESERVE_KIB = 2176*1024
S03_NATIVE_EXPECTED_KIB = 1250*1024
S03_NATIVE_CAP_KIB = 1328*1024
S03_NATIVE_BOUNDED_START_KIB = 1280*1024
S03_NATIVE_BOUNDED_STOP_KIB = 1304*1024
S03_VERIFIED_BOUNDED_START_KIB = 800*1024
S03_NATIVE_PRESSURE_LIMIT = .25
S03_REMAINING_UNIT = 'dexmv-s19-s03-remaining-panels.service'
S03_NATIVE_UNIT = 'dexmv-s19-s03-native-panels.service'
S03_NATIVE_ISOLATED_UNIT = 'dexmv-s19-s03-native-isolated.service'
S03_VERIFIED_ISOLATED_UNIT = 'dexmv-s19-s03-verified-isolated.service'
S03_CONTROLS_ISOLATED_UNIT = 'dexmv-s19-s03-controls-isolated.service'
S02_MATRIX_UNIT = 'dexmv-s19-cube-matrix.service'
S02_REPEAT_QUEUE_UNIT = 'dexmv-s02-repeat-queue.service'
SERIAL_QUEUE_UNITS = {f'dexmv-s19-{name}.service' for name in ORDER}
SERIAL_ZERO_SWAP_PRESSURE_LIMIT = .10
S03_ZERO_SWAP_LIMITS = {
    S03_NATIVE_ISOLATED_UNIT: (S03_NATIVE_EXPECTED_KIB, S03_NATIVE_CAP_KIB),
    S03_VERIFIED_ISOLATED_UNIT: (1408*1024, 1472*1024),
    S03_CONTROLS_ISOLATED_UNIT: (1280*1024, 1472*1024),
}
S03_COOPERATIVE_CAPS = {unit: S03_ZERO_SWAP_LIMITS[unit][1]*1024
                        for unit in (S03_VERIFIED_ISOLATED_UNIT, S03_CONTROLS_ISOLATED_UNIT)}
S03_OVERLAP_PEER_CAPS = {'dexmv-s19-s12-batch-probe.service': 1280*1024**2,
                        'dexmv-s19-s02-repeat-isolated.service': 1920*1024**2}
REPLAY_ADMISSION_DIRECTORY = OUTPUT/'queue_scripts/replay_admission'


def record(message):
    print(datetime.now().astimezone().isoformat(timespec='seconds'), message, flush=True)


def service_command(service):
    match = re.search(r'argv\[\]=(.*?) ; ignore_errors=', service['ExecStart'])
    if match is None:
        raise ValueError(f'Missing restart arguments for {service["Id"]}')
    argv = shlex.split(match.group(1))
    if not argv or service['WorkingDirectory'] != str(ROOT):
        raise ValueError(f'Unexpected work directory or command for {service["Id"]}')
    max_memory = int(service['MemoryMax'])
    if not 0 < int(service['MemoryHigh']) <= max_memory <= 4*1024**3:
        raise ValueError(f'Invalid memory cap for {service["Id"]}')
    log = OUTPUT/'queue_scripts'/f'{service["Id"].removesuffix(".service")}.serial.log'
    properties = {key: service[key] for key in ('MemoryHigh', 'MemoryMax', 'MemorySwapMax', 'Nice')}
    properties.update(StandardOutput=f'append:{log}', StandardError=f'append:{log}')
    quota = service['CPUQuotaPerSecUSec']
    if quota != 'infinity':
        if not quota.endswith('s') or not quota[:-1].isdigit():
            raise ValueError(f'Unexpected saved CPU quota for {service["Id"]}')
        properties['CPUQuota'] = f'{100*int(quota[:-1])}%'
    return ['systemd-run', '--user', '--wait', '--collect', f'--unit={service["Id"]}',
            f'--working-directory={ROOT}', *(f'--property={key}={value}' for key, value in properties.items()),
            '--', *argv]


def planned_services(snapshot, *, resume_admitted_s03=False):
    services = {row['Id']: row for row in snapshot['paused_services']}
    s15 = 'dexmv-s19-disturbance-curriculum.service'
    services.setdefault(s15, dict(Id=s15, WorkingDirectory=str(ROOT),
        ExecStart='{ path=/usr/bin/bash ; argv[]=/usr/bin/bash '
                  'artifacts/orca_benchmark_suite/S19/queue_scripts/disturbance-curriculum.sh ; ignore_errors=no ; }',
        MemoryHigh=str(3*1024**3), MemoryMax=str(4*1024**3), MemorySwapMax=str(384*1024**2),
        CPUQuotaPerSecUSec='infinity', Nice='5'))
    ordered = [f'dexmv-s19-{name}.service' for name in ORDER]
    if set(services) != set(ordered):
        raise ValueError('The saved service list and serial plan do not cover the same work')
    plan = []
    for unit in ordered:
        service = services[unit]
        command = service_command(service)
        cap_kib = int(service['MemoryMax']) // 1024
        swap_cap = int(service['MemorySwapMax'])
        if not 0 <= swap_cap <= 512*1024**2:
            raise ValueError(f'Unexpected swap cap for {unit}')
        swap_minimum = DESKTOP_SWAP_RESERVE_KIB + (swap_cap+1023)//1024
        command.insert(command.index('--'), f'--setenv={SWAP_ADMISSION_ENV}={swap_minimum}')
        reserve = cap_kib + DESKTOP_RESERVE_KIB
        minimum = max(MIN_AVAILABLE_KIB, reserve)
        if resume_admitted_s03 and unit == S03_REMAINING_UNIT:
            if int(service['MemoryMax']) > S03_REPLAY_MEMORY_LIMIT:
                raise ValueError('The resumed S03 worker must be capped at 2.25 GiB or less')
            minimum = reserve
            command.insert(command.index('--'), f'--setenv={S03_REPLAY_MINIMUM_ENV}={minimum}')
        plan.append((unit, command, minimum, swap_minimum))
    return plan


def s03_zero_swap_budget(unit, desktop_reserve=None):
    forecast, cap = S03_ZERO_SWAP_LIMITS[unit]
    if unit == S03_CONTROLS_ISOLATED_UNIT and desktop_reserve is None:
        # Control modes commit independently and release their compilation caches.
        return S03_CONTROLS_DESKTOP_RESERVE_KIB, forecast, cap-112*1024
    if desktop_reserve is None:
        return S03_NATIVE_RESERVE_KIB, forecast, None
    if not 2*1024**2 <= desktop_reserve <= S03_NATIVE_RESERVE_KIB:
        raise ValueError('A custom S03 desktop reserve must be between 2 GiB and the default reserve')
    if unit == S03_NATIVE_ISOLATED_UNIT:
        return desktop_reserve, S03_NATIVE_BOUNDED_START_KIB, S03_NATIVE_BOUNDED_STOP_KIB
    if unit == S03_VERIFIED_ISOLATED_UNIT:
        return desktop_reserve, S03_VERIFIED_BOUNDED_START_KIB, None
    return desktop_reserve, forecast, None


def s03_native_phase(snapshot, *, isolate_conditions=False, no_swap=False, desktop_reserve=None):
    service = next(row for row in snapshot['paused_services'] if row['Id'] == S03_REMAINING_UNIT)
    unit = S03_NATIVE_ISOLATED_UNIT if isolate_conditions else S03_NATIVE_UNIT
    mode = 'isolated' if isolate_conditions else '1'
    cap = (S03_NATIVE_CAP_KIB if isolate_conditions else 1536*1024)*1024
    if desktop_reserve is not None and not no_swap:
        raise ValueError('A custom S03 reserve requires isolated zero-swap mode')
    buffer_mib = 16 if desktop_reserve is not None else (64 if no_swap else 128)
    high = min(int(service['MemoryHigh']), cap-buffer_mib*1024**2)
    native = dict(service, Id=unit, MemoryMax=str(cap), MemoryHigh=str(high))
    minimum = DESKTOP_RESERVE_KIB + cap//1024
    if no_swap:
        if not isolate_conditions:
            raise ValueError('Zero-swap mode requires one S03 condition per evaluator')
        native['MemorySwapMax'] = '0'
        reserve, forecast, _ = s03_zero_swap_budget(unit, desktop_reserve)
        minimum = reserve+forecast
    command = service_command(native)
    option_end = command.index('--')
    command[option_end:option_end] = [
        f'--setenv={S03_REPLAY_MINIMUM_ENV}={minimum}', f'--setenv=DEXMV_S19_S03_NATIVE_ONLY={mode}',
    ]
    if no_swap:
        command.insert(option_end, f'--setenv={S03_NATIVE_NO_SWAP_ENV}=1')
    if desktop_reserve is not None:
        command.insert(option_end, f'--setenv={S03_NATIVE_RESERVE_ENV}={desktop_reserve}')
    return unit, command, minimum, 0 if no_swap else MIN_SWAP_FREE_KIB


def admission_status(minimum_available, *, min_swap_free=MIN_SWAP_FREE_KIB, pressure_limit=.5,
                     own_unit=None, bounded_peers=None, waiting_peers=()):
    active = subprocess.check_output(ACTIVE, text=True)
    meminfo = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    available, swap = (int(meminfo[key].split()[0]) for key in ('MemAvailable', 'SwapFree'))
    pressure = next(line for line in Path('/proc/pressure/memory').read_text().splitlines()
                    if line.startswith('full '))
    full_avg10 = float(pressure.split()[1].split('=')[1])
    units = [line.split()[0] for line in active.splitlines() if line.strip()
             and line.split()[0] not in ('dexmv-s19-serial-queue.service', own_unit)]
    if bounded_peers:
        group = Path('/sys/fs/cgroup')/next(
            line[3:].lstrip('/') for line in Path('/proc/self/cgroup').read_text().splitlines()
            if line.startswith('0::'))
        blockers = []
        for unit in units:
            if unit not in bounded_peers:
                blockers.append(unit)
                continue
            peer = group.with_name(unit)
            try:
                limit = int((peer/'memory.max').read_text())
                swap_limit = (peer/'memory.swap.max').read_text().strip()
                pages = dict(line.split() for line in (peer/'memory.stat').read_text().splitlines())
                resident = sum(int(pages[key]) for key in ('anon', 'kernel', 'shmem'))
            except (OSError, ValueError, KeyError):
                blockers.append(unit)
                continue
            if swap_limit != '0' or not 0 < limit <= bounded_peers[unit]:
                blockers.append(unit)
            elif unit not in waiting_peers:
                minimum_available += max(0, limit-resident)//1024
        units = blockers
    ready = not units and available >= minimum_available and swap >= min_swap_free and full_avg10 < pressure_limit
    return ready, (f'available={available} KiB required={minimum_available} KiB '
                   f'swap_free={swap} KiB swap_required={min_swap_free} KiB full_avg10={full_avg10} '
                   f'active={",".join(units)}')


def serial_admission(unit, minimum, swap_minimum, pressure_limit):
    if unit == S02_MATRIX_UNIT:
        group = Path('/sys/fs/cgroup')/next(
            line[3:].lstrip('/') for line in Path('/proc/self/cgroup').read_text().splitlines()
            if line.startswith('0::'))
        try:
            events = (group.with_name(S02_REPEAT_QUEUE_UNIT)/'cgroup.events').read_text()
        except FileNotFoundError:
            events = ''
        if 'populated 1' in events.splitlines():
            return None, f'waiting for the active isolated queue {S02_REPEAT_QUEUE_UNIT}'
    ready, status = admission_status(minimum, min_swap_free=swap_minimum, pressure_limit=pressure_limit)
    if ready:
        return 'configured', status
    if unit in SERIAL_QUEUE_UNITS:
        ready, zero_swap_status = admission_status(minimum, min_swap_free=0,
                                                   pressure_limit=SERIAL_ZERO_SWAP_PRESSURE_LIMIT)
        if ready:
            return 'zero_swap', zero_swap_status
    return None, status


def zero_swap_command(command):
    target = command.index('--')
    overrides = {'--property=MemorySwapMax': '--property=MemorySwapMax=0',
                 f'--setenv={SWAP_ADMISSION_ENV}': f'--setenv={SWAP_ADMISSION_ENV}=0'}
    options = [overrides.get(item.rpartition('=')[0], item) for item in command[:target]]
    return options + command[target:]


def s03_completed_by_isolated_workers():
    cube = OUTPUT/'cube'
    suite = OUTPUT.parent
    try:
        progress = json.loads((cube/'s03_verified_progress.json').read_text())
        if (not progress['complete'] or progress['verified_panels'] != progress['expected_panels']
                or progress['committed_cases'] != progress['expected_cases']
                or progress['committed_rollouts'] != progress['expected_rollouts']):
            return False
        frozen = (suite/'S03/evaluation_protocol.json').read_bytes()
        protocol_hash = sha256(frozen).hexdigest()
        seeds = json.loads((suite/'S04/protocol.json').read_text())['training_seeds']
        if (progress['evaluation_protocol_sha256'] != protocol_hash
                or set(progress['train_seeds']) != set(map(str, seeds))
                or (progress['expected_panels'], progress['expected_cases'], progress['expected_rollouts'])
                != (756, 151_200, 163_200)):
            return False
        development = cube/'S03_development'
        training = json.loads((development/'progress.json').read_text())
        force = json.loads((development/'force_development/comparison.json').read_text())
        if (training['verified_training_arms'] != 32 or training['expected_training_arms'] != 32
                or force['matched_qpos'] is not True or set(force['results']) != {'original', 'recovery_R1'}
                or any(len(result['ladder']) != 4 for result in force['results'].values())):
            return False
        for seed in seeds:
            pair = json.loads((cube/f's{seed}'/'paired_S03_full.json').read_text())
            if (pair['complete'] is not True or pair['training_seed'] != seed
                    or pair['evaluation_protocol_sha256'] != protocol_hash):
                return False
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return False
    return True


def s02_completed_by_isolated_workers():
    output = OUTPUT/'cube/S02_repeats'
    try:
        data = (OUTPUT.parent/'S02/protocol.json').read_bytes()
        protocol = json.loads(data)
        result = json.loads((output/'cube_matrix.json').read_text())
        seeds, conditions = protocol['train_seeds'], protocol['benchmark_names']
        runs = len(seeds)*(len(protocol['recipes'])+1)
        expected = dict(training_runs=runs, independent_nominal_curves=runs,
                        matched_terminal_panels=runs*len(conditions), reference_only_panels=len(conditions),
                        half_gain_nominal_panels=len(seeds), archived_weight_calibration_panels=4)
        if (result['complete'] is not True or result['protocol_sha256'] != sha256(data).hexdigest()
                or result['training_seeds'] != seeds or result['testing_seeds'] != protocol['test_seeds']
                or result['coverage'] != {k: dict(verified=n, expected=n) for k, n in expected.items()}):
            return False
        friction = output/'friction_supervision_ablation'
        plan = (friction/'protocol.json').read_bytes()
        comparison = json.loads((friction/'comparison.json').read_text())
        return (comparison['complete'] is True and comparison['protocol_sha256'] == sha256(plan).hexdigest()
                and json.loads(plan)['seeds'] == protocol['test_seeds']
                and comparison['cases'] == len(protocol['test_seeds'])
                and set(comparison['arms']) == {'nominal', 'recovery'}
                and all(row['verified'] == comparison['cases'] for row in comparison['arms'].values()))
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return False


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--start-at', choices=ORDER, help='Resume at the named service after prior jobs have completed')
    parser.add_argument('--resume-admitted-s03', action='store_true',
                        help='Reapply the desktop reserve to the capped S03 worker at a committed replay boundary')
    parser.add_argument('--s03-native-first', action='store_true',
                        help='Complete the lighter native PPO panels before the full S03 worker')
    parser.add_argument('--s03-native-isolated', action='store_true',
                        help='Use a fresh evaluator per native PPO condition and a smaller memory cap')
    parser.add_argument('--s03-native-no-swap', action='store_true',
                        help='Admit the isolated S03 native phase based on RAM and pressure with swap disabled')
    parser.add_argument('--s03-native-desktop-reserve-kib', type=int,
                        help='Set a live-monitored desktop reserve for isolated native replay')
    args = parser.parse_args()
    if args.resume_admitted_s03 and args.start_at != 's03-remaining-panels':
        parser.error('--resume-admitted-s03 requires --start-at s03-remaining-panels')
    if args.s03_native_first and not args.resume_admitted_s03:
        parser.error('--s03-native-first requires --resume-admitted-s03')
    if args.s03_native_isolated and not args.s03_native_first:
        parser.error('--s03-native-isolated requires --s03-native-first')
    if args.s03_native_no_swap and not args.s03_native_isolated:
        parser.error('--s03-native-no-swap requires --s03-native-isolated')
    if args.s03_native_desktop_reserve_kib is not None and not args.s03_native_no_swap:
        parser.error('--s03-native-desktop-reserve-kib requires --s03-native-no-swap')
    snapshot = json.loads(args.snapshot.read_text())
    plan = planned_services(snapshot, resume_admitted_s03=args.resume_admitted_s03)
    if args.start_at:
        plan = plan[ORDER.index(args.start_at):]
    if args.s03_native_first:
        plan.insert(0, s03_native_phase(snapshot, isolate_conditions=args.s03_native_isolated,
                                        no_swap=args.s03_native_no_swap,
                                        desktop_reserve=args.s03_native_desktop_reserve_kib))
    if args.audit:
        for unit, _, minimum, swap_minimum in plan:
            fallback = ' zero_swap_if_idle_below_0.10_pressure' if unit in SERIAL_QUEUE_UNITS else ''
            print(unit, f'required={minimum} KiB swap_required={swap_minimum} KiB{fallback}')
        return 0
    with (OUTPUT/'queue_scripts/serial_queue.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        failures = []
        verifiers = {S03_REMAINING_UNIT: s03_completed_by_isolated_workers,
                     S02_MATRIX_UNIT: s02_completed_by_isolated_workers}
        for unit, command, minimum, swap_minimum in plan:
            verified = verifiers.get(unit)
            if verified is not None and verified():
                record(f'SKIP {unit}: all registered replays and paired reports verified')
                continue
            no_swap = args.s03_native_no_swap and unit == S03_NATIVE_ISOLATED_UNIT
            pressure_limit = S03_NATIVE_PRESSURE_LIMIT if no_swap else .5
            mode, status = serial_admission(unit, minimum, swap_minimum, pressure_limit)
            record(f'WAIT {unit} {status}')
            stable = int(mode is not None)
            complete = False
            while stable < 3 and not complete:
                sleep(5 if mode else 30)
                candidate, status = serial_admission(unit, minimum, swap_minimum, pressure_limit)
                stable = (stable+1 if candidate == mode else 1) if candidate else 0
                mode = candidate
                complete = verified is not None and verified()
            if complete:
                record(f'SKIP {unit}: all registered replays and paired reports verified')
                continue
            if mode == 'zero_swap':
                command = zero_swap_command(command)
            record(f'START {unit} {status} mode={mode}')
            code = subprocess.run(command, cwd=ROOT).returncode
            record(f'EXIT {unit} code={code}')
            if code:
                failures.append(unit)
        record(f'Finished serial service list. Failed: {", ".join(failures) or "none"}')
        return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
