"""Run the registered S13 replays with the shared S19 memory reservation."""

from argparse import ArgumentParser
from contextlib import suppress
from fcntl import LOCK_EX, LOCK_NB, flock
from os import EX_TEMPFAIL, environ, killpg
from pathlib import Path
from signal import SIGKILL, SIGTERM
from subprocess import Popen, TimeoutExpired, run
import sys
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[5]/'scripts'))

import schedule
from s15_first_repeat import gate_waiters
from s19_replay_memory import replay_pressure
from staged_s05_overlap import admission


UNIT = 'dexmv-s19-s13-e1-bounded.service'
QUEUE = 's19-s13-e1-queue.service'
LIMIT_MIB = 1408
DESKTOP_KIB = 2304 * 1024
PEERS = {'dexmv-s19-s15-early-repeat.service': 1536 * 1024**2,
         'dexmv-s19-s16-compact-nominal.service': 704 * 1024**2}
OUTPUT = schedule.OUTPUT/'S13'
RUNNER = schedule.OUTPUT.parent/'S17/F01_registered/reproduction/python_cpu'
GPU_RUNNER = Path('/home/ll/miniconda3/envs/aero_rl/bin/python')
ENTRY = schedule.ROOT/'scripts/resume_s19_s13_e1.py'
EXTENSION_ENTRY = ENTRY.with_name('resume_s19_s13_extension.py')
DIRECTIONAL_ENTRY = ENTRY.with_name('run_s19_s13_directional.py')
DIRECTIONAL_ANALYSIS = ENTRY.with_name('analyze_s13_e2.py')
TIMING_ENTRY = ENTRY.with_name('run_s19_s13_update_timing.py')
REPORTER = ENTRY.with_name('report_s19_s13_e1.py')
EXTENSIONS = ('E1_push_extension', 'E1_push_extension2', 'E1_push_extension3', 'E1_push_extension4')
DIRECTIONAL_STAGES = ('E2', 'E2_validation', 'E2_analysis')
TIMING_STAGES = ('timing_original', 'timing_recovery_R1', 'timing_compare')
GPU_TIMING_STAGES = tuple(f'gpu_{stage}' for stage in TIMING_STAGES)
GATE = schedule.REPLAY_ADMISSION_DIRECTORY/'admission.lock'
REPLAY_HANDOFF = ('dexmv-s19-s12-batch-probe.service', 'dexmv-s19-s16-compact-nominal.service')


def admitted(gate):
    try:
        flock(gate, LOCK_EX | LOCK_NB)
    except BlockingIOError:
        owned, _ = gate_waiters(GATE, PEERS, ())
        if not owned:
            return False, 'waiting for the shared reservation owner'
    return admission(LIMIT_MIB, DESKTOP_KIB, PEERS)


def ready():
    with GATE.open('a') as gate:
        return admitted(gate)


def completion(stage):
    if stage == 'E2_analysis':
        return OUTPUT/'E2'/'analysis'/'analysis_cost.json'
    if stage in (*TIMING_STAGES, *GPU_TIMING_STAGES):
        root = OUTPUT/('E0_update_timing_gpu' if stage in GPU_TIMING_STAGES else 'E0_update_timing')
        method = stage.removeprefix('gpu_').removeprefix('timing_')
        return root/'paired_timing.json' if method == 'compare' else root/method/'verification.json'
    return OUTPUT/stage/'summary.json'


def pending_stages(stages=('E1', *EXTENSIONS, *DIRECTIONAL_STAGES, *TIMING_STAGES, *GPU_TIMING_STAGES)):
    return (stage for stage in stages if not completion(stage).is_file())


def populated(unit):
    events = schedule.PARENT_GROUP.with_name(unit)/'cgroup.events'
    try:
        return 'populated 1' in events.read_text().splitlines()
    except FileNotFoundError:
        return False


def checkpoint_handoff_ready():
    """Let completed S12 and S16 batches release their slots for an eligible S13 job."""
    if not populated(QUEUE) or populated(UNIT) or next(pending_stages(), None) is None:
        return False
    return admission(LIMIT_MIB, DESKTOP_KIB, PEERS, after_exit=REPLAY_HANDOFF)[0]


def replay(group, stage):
    runner, env = RUNNER, None
    if stage == 'E1':
        args = [ENTRY]
    elif stage in EXTENSIONS:
        args = [EXTENSION_ENTRY, '--stage', stage]
    elif stage == 'E2_analysis':
        args = [DIRECTIONAL_ANALYSIS, '--input', OUTPUT/'E2', '--extra', OUTPUT/'E2_validation']
    elif stage in (*TIMING_STAGES, *GPU_TIMING_STAGES):
        method = stage.removeprefix('gpu_').removeprefix('timing_')
        backend = 'gpu' if stage in GPU_TIMING_STAGES else 'cpu'
        args = [TIMING_ENTRY, '--method', method, '--backend', backend]
        if backend == 'gpu' and method != 'compare':
            memory = run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, check=False)
            free_mib = memory.stdout.splitlines()
            if memory.returncode or not free_mib or not free_mib[0].strip().isdecimal() or int(free_mib[0]) < 3584:
                print('S13 GPU timing is waiting for GPU memory', flush=True)
                return EX_TEMPFAIL
            runner = GPU_RUNNER
            env = dict(environ, JAX_PLATFORMS='cuda,cpu', XLA_PYTHON_CLIENT_PREALLOCATE='false',
                       XLA_PYTHON_CLIENT_MEM_FRACTION='.35', OPENBLAS_NUM_THREADS='1',
                       OMP_NUM_THREADS='1')
    else:
        args = [DIRECTIONAL_ENTRY, '--stage', stage]
    command = [str(runner), '-B', *map(str, args)]
    process = Popen(command, cwd=schedule.ROOT, env=env, start_new_session=True)
    pressure_since = None
    try:
        while process.poll() is None:
            available, pressure, nonfile, current, reclaimable = schedule.sample()
            charged = max(nonfile, current-reclaimable)
            pressure_since, must_yield = replay_pressure(
                available, pressure, charged, pressure_since, monotonic(), reserve_kib=DESKTOP_KIB,
                headroom_kib=512*1024, cap_bytes=LIMIT_MIB*1024**2, low_headroom_pressure=.12)
            if must_yield:
                print(f'S13 {stage} yielding', available, pressure, charged, flush=True)
                return EX_TEMPFAIL
            sleep(.25)
        code = process.returncode
        if code == 0 and stage in EXTENSIONS:
            return run([sys.executable, '-B', str(REPORTER), '--extension', stage],
                       cwd=schedule.ROOT, check=False).returncode
        return code
    finally:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                killpg(process.pid, SIGTERM)
            try:
                process.wait(timeout=3)
            except TimeoutExpired:
                with suppress(ProcessLookupError):
                    killpg(process.pid, SIGKILL)
                process.wait()
        for name in ('memory.peak', 'memory.swap.current', 'memory.events'):
            print(name, (group/name).read_text().strip(), flush=True)


def worker(stage):
    group = schedule.PARENT_GROUP
    if (group.name != UNIT or int((group/'memory.max').read_text()) != LIMIT_MIB * 1024**2
            or (group/'memory.swap.max').read_text().strip() != '0'):
        raise RuntimeError('S13 requires its bounded zero-swap allocation')
    with GATE.open('a') as gate:
        allowed, status = admitted(gate)
        print(f'S13 {stage} admission', status, flush=True)
        return replay(group, stage) if allowed else EX_TEMPFAIL


def queue_stage(stage):
    summary = completion(stage)
    logs = OUTPUT/f'{stage}_bounded_20261203.log'
    while not summary.is_file():
        allowed, status = ready()
        print(f'S13 {stage} waiting for admission', status, flush=True)
        if not allowed:
            sleep(30)
            continue
        code = run([
            'systemd-run', '--user', '--wait', '--collect', f'--unit={UNIT}',
            f'--working-directory={schedule.ROOT}', f'--property=MemoryMax={LIMIT_MIB}M',
            '--property=MemoryHigh=1344M', '--property=MemorySwapMax=0', '--property=Nice=8',
            f'--property=StandardOutput=append:{logs}', f'--property=StandardError=append:{logs}',
            '--', sys.executable, '-B', str(Path(__file__).resolve()), '--worker', stage,
        ], cwd=schedule.ROOT, check=False).returncode
        if code == EX_TEMPFAIL:
            sleep(30)
        elif code or not summary.is_file():
            raise RuntimeError(f'S13 {stage} exited with {code} before committing its registered summary')
    print(f'S13 {stage} complete', summary, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group()
    command.add_argument('--worker', choices=('E1', *EXTENSIONS, *DIRECTIONAL_STAGES, *TIMING_STAGES,
                                              *GPU_TIMING_STAGES))
    command.add_argument('--audit-admission', action='store_true')
    command.add_argument('--extensions', dest='stages', action='store_const', const=EXTENSIONS)
    command.add_argument('--directional', dest='stages', action='store_const', const=DIRECTIONAL_STAGES)
    command.add_argument('--timing', dest='stages', action='store_const', const=TIMING_STAGES)
    command.add_argument('--gpu-timing', dest='stages', action='store_const', const=GPU_TIMING_STAGES)
    parser.set_defaults(stages=('E1',))
    options = parser.parse_args()
    if options.audit_admission:
        print(ready())
        return 0
    if options.worker:
        return worker(options.worker)
    for stage in pending_stages(options.stages):
        queue_stage(stage)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
