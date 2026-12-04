"""Continue specified historical PPO repeats inside a bounded CPU allocation."""
from argparse import ArgumentParser
from fcntl import LOCK_EX, LOCK_NB, flock
from os import EX_TEMPFAIL, killpg, major, minor
from pathlib import Path
from runpy import run_path
from signal import SIGTERM, SIGKILL
from subprocess import Popen, TimeoutExpired
from time import monotonic, sleep, time

import schedule
from s19_replay_memory import replay_pressure
from staged_s05_overlap import admission


DESKTOP_KIB = 2048*1024
FIRST_PPO_BASE = schedule.OUTPUT/'S15/repeats/r1/ppo/base/summary.json'
S12_HANDOFF_GRACE_SEC = 120
S16_PEER = 'dexmv-s19-s16-compact-nominal.service'
S16_CAP = {S16_PEER: 704*1024**2}
REPLAY_PEERS = ('dexmv-s19-s03-controls-isolated.service', 'dexmv-s19-s02-repeat-isolated.service')
S05 = schedule.OUTPUT/'S05/development_history'
S05_PROOF = S05/'mapping/8063a4cd034568b11b296f4c8a0e48061de4fbc85bc3db196c8484e0bd94b847/verified_historical_mapping.json'
S05_MOUNT_RECIPES = ('T05_original_mount_residual', 'T06_learning_rate')
JOBS = {
    's15': (2304, ('scripts/run_s19_s15_matrix.py', '--repeat', '1', '--method', 'recovery')),
    's15-base': (1536, ('scripts/run_s19_s15_matrix.py', '--repeat', '1', '--method', 'recovery', '--base-only')),
    's15-adapt': (1536, ('scripts/run_s19_s15_matrix.py', '--repeat', '1', '--method', 'recovery', '--adapt-only')),
    's15-residual-base': (1536, ('scripts/run_s19_s15_matrix.py', '--repeat', '1', '--method', 'residual', '--base-only')),
    's15-residual-adapt': (1536, ('scripts/run_s19_s15_matrix.py', '--repeat', '1', '--method', 'residual', '--adapt-only')),
    's05': (1728, ('scripts/run_s19_pad_history.py', '--task', 'S05', '--only',
                   'T03_source_up_residual', 'T04_height_feedback', '--minimum-memory-kib', '3145728')),
    's05-mount': (1728, ('scripts/run_s19_pad_history.py', '--task', 'S05', '--only',
                         *S05_MOUNT_RECIPES, '--minimum-memory-kib', '3145728')),
    's05-zero': (1152, (str(Path(__file__).with_name('pad_zero_checkpoints.py')), str(S05),
                       '--recipes', 'T03_source_up_residual', 'T04_height_feedback', '--proof', str(S05_PROOF))),
}


def s16_running():
    peer = schedule.PARENT_GROUP.with_name(S16_PEER)
    try:
        return ('populated 1' in (peer/'cgroup.events').read_text().splitlines()
                and int((peer/'memory.current').read_text()) >= 256*1024**2)
    except FileNotFoundError:
        return False


def current_processes(unit):
    try:
        return set((schedule.PARENT_GROUP.with_name(unit)/'cgroup.procs').read_text().split())
    except FileNotFoundError:
        return set()


def gate_waiters(gate, owner_units, waiting_units):
    owner_pids = set().union(*(current_processes(unit) for unit in owner_units))
    if not owner_pids:
        return False, ()
    inode = gate.stat()
    identity = f'{major(inode.st_dev):02x}:{minor(inode.st_dev):02x}:{inode.st_ino}'
    try:
        locks = [line.split() for line in Path('/proc/locks').read_text().splitlines()]
    except PermissionError:
        return False, ()
    relevant = [row for row in locks if len(row) in (8, 9) and row[-3] == identity
                and row[-7:-4] == ['FLOCK', 'ADVISORY', 'WRITE']]
    owners = {row[0] for row in relevant if len(row) == 8 and row[-4] in owner_pids}
    if not owners:
        return False, ()
    blocked = {row[-4] for row in relevant if len(row) == 9 and row[1] == '->' and row[0] in owners}
    waiting = []
    for unit in waiting_units:
        pids = current_processes(unit)
        # A worker with a running evaluator can still grow, so only waive the
        # reservation for a lone coordinator blocked by this very gate.
        if len(pids) == 1 and pids <= blocked:
            waiting.append(unit)
    return True, waiting


def waiting_on_s16(gate):
    return gate_waiters(gate, (S16_PEER,), REPLAY_PEERS)


def base_admission(limit_mib, gate, *, after_exit=()):
    owned, waiting = waiting_on_s16(gate)
    ready, status = admission(limit_mib, DESKTOP_KIB, S16_CAP, waiting=waiting, after_exit=after_exit)
    if waiting:
        status += ' gate_waiters='+','.join(waiting)
    return ready, status, owned


def run_repeat(group, params, limit_mib, *, resume_base, common_gate=None):
    runner = schedule.OUTPUT.parent/'S17/F01_registered/reproduction/python_cpu'
    command = [str(runner), '-B', *params]
    print('Starting registered training', list(params), flush=True)
    process = Popen(command, cwd=schedule.ROOT, start_new_session=True)
    stats_peak = 0
    hot_since = None
    handoff_since = None
    stop_bytes = (limit_mib-96)*1024**2
    try:
        while process.poll() is None:
            now = monotonic()
            if common_gate is not None and not s16_running():
                try:
                    flock(common_gate, LOCK_EX | LOCK_NB)
                except BlockingIOError:
                    # S16 can release its evaluator memory before dropping the gate.
                    # Credit that owner until the gate transfers and keep watching RAM.
                    owner_is_s16, _ = waiting_on_s16(Path(common_gate.name))
                    handoff_since = None if owner_is_s16 else (handoff_since or now)
                    if handoff_since is not None and now-handoff_since >= 3:
                        print('Training yielded to an unrecognized admission gate owner', flush=True)
                        return EX_TEMPFAIL
                else:
                    # The caller holds the acquired gate until training exits.
                    common_gate = None
            else:
                handoff_since = None
            available, pressure, nonfile, current, reclaimable = schedule.sample()
            charged = max(nonfile, current-reclaimable)
            stats_peak = max(stats_peak, charged)
            if resume_base:
                hot_since, must_yield = replay_pressure(
                    available, pressure, charged, hot_since, now, reserve_kib=DESKTOP_KIB,
                    headroom_kib=768*1024, cap_bytes=limit_mib*1024**2, low_headroom_pressure=.12)
            else:
                hot_since = (hot_since or now) if pressure >= .25 else None
                must_yield = (available < DESKTOP_KIB or charged >= stop_bytes or pressure >= .5
                              or (hot_since is not None and now-hot_since >= 3))
            if must_yield:
                print(f'Training yielded safely {available=} {pressure=} {charged=}', flush=True)
                return EX_TEMPFAIL
            sleep(.2)
        return process.returncode
    finally:
        if process.poll() is None:
            killpg(process.pid, SIGTERM)
            try:
                process.wait(timeout=4)
            except TimeoutExpired:
                killpg(process.pid, SIGKILL)
                process.wait()
        print('Peak charged bytes', stats_peak, flush=True)
        for name in ('memory.events', 'memory.peak', 'memory.swap.current'):
            print(name, (group/name).read_text().strip(), flush=True)


def start_registered_stage(group, params, limit_mib, gate, label):
    with gate.with_name('s15_base.lock').open('a') as single, gate.open('a') as common:
        try:
            flock(single, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            return EX_TEMPFAIL
        consecutive = 0
        for _ in range(8):
            ready, status, _ = base_admission(limit_mib, gate)
            consecutive = consecutive+1 if ready else 0
            print(label, status, flush=True)
            if consecutive >= 3:
                try:
                    flock(common, LOCK_EX | LOCK_NB)
                except BlockingIOError:
                    ready, status, owned = base_admission(limit_mib, gate)
                    if ready and owned and s16_running():
                        print('Training admitted alongside the active S16 reservation', status, flush=True)
                        return run_repeat(group, params, limit_mib, resume_base=True, common_gate=common)
                else:
                    ready, status = admission(limit_mib, DESKTOP_KIB, S16_CAP)
                    if ready:
                        return run_repeat(group, params, limit_mib, resume_base=True)
                    return EX_TEMPFAIL
            sleep(3)
    return EX_TEMPFAIL


def yield_first_ppo_adaptation_to_s12(stage, group):
    if stage != (1, 'ppo', 'adapt'):
        return False
    try:
        checkpoint_age = time()-FIRST_PPO_BASE.stat().st_mtime
    except FileNotFoundError:
        return False
    if not 0 <= checkpoint_age <= S12_HANDOFF_GRACE_SEC:
        return False
    replay = run_path(str(Path(__file__).resolve().parents[1]/'s12-nominal-holdout.py'))
    return replay['stiff_bc_handoff_ready'](after_exit=(group.name,))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('job', choices=(*JOBS, 's15-stage'))
    parser.add_argument('--repeat', type=int, choices=(1, 2, 3))
    parser.add_argument('--arm', choices=('recovery', 'residual', 'guided', 'ppo'))
    parser.add_argument('--stage', choices=('base', 'adapt'))
    args = parser.parse_args()
    stage = args.repeat, args.arm, args.stage
    if args.job == 's15-stage':
        if any(value is None for value in stage):
            parser.error('s15-stage requires --repeat, --arm and --stage')
        limit_mib = 1536
        params = ('scripts/run_s19_s15_matrix.py', '--repeat', str(args.repeat), '--method', args.arm,
                  f'--{args.stage}-only')
    else:
        if any(value is not None for value in stage):
            parser.error('--repeat, --arm and --stage require s15-stage')
        limit_mib, params = JOBS[args.job]
    group = schedule.PARENT_GROUP
    if (int((group/'memory.max').read_text()) != limit_mib*1024**2
            or (group/'memory.swap.max').read_text().strip() != '0'):
        raise ValueError(f'{args.job} requires its {limit_mib} MiB zero-swap process group')
    if args.job == 's15-stage' and yield_first_ppo_adaptation_to_s12(stage, group):
        print('Giving the ready S12 transfer a slot after the completed PPO base stage', flush=True)
        return EX_TEMPFAIL
    gate = schedule.REPLAY_ADMISSION_DIRECTORY/'admission.lock'
    if args.job in ('s15-stage', 's15-base', 's15-adapt', 's15-residual-base', 's15-residual-adapt', 's05-mount'):
        return start_registered_stage(group, params, limit_mib, gate, ' '.join(params[1:]))
    deadline = monotonic()+24
    previous = None
    while monotonic() < deadline:
        with gate.open('a') as lock:
            try:
                flock(lock, LOCK_EX | LOCK_NB)
            except BlockingIOError:
                pass
            else:
                ready, status = admission(limit_mib, DESKTOP_KIB)
                if status != previous:
                    print(status, flush=True)
                previous = status
                for _ in range(2):
                    if not ready:
                        break
                    sleep(2)
                    ready, status = admission(limit_mib, DESKTOP_KIB)
                if ready:
                    print(args.job, 'admitted', status, flush=True)
                    return run_repeat(group, params, limit_mib, resume_base=args.job == 's15-base')
        sleep(3)
    print(args.job, 'waiting for host headroom', flush=True)
    return EX_TEMPFAIL


if __name__ == '__main__':
    raise SystemExit(main())
