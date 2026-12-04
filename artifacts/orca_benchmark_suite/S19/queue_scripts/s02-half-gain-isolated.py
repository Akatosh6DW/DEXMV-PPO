"""Continue registered S02 training and evaluation within a memory allocation."""

from contextlib import suppress
from csv import DictReader
from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock
from hashlib import sha256
from json import dumps, loads
from os import EX_TEMPFAIL, killpg, major, minor
from pathlib import Path
from signal import SIGKILL, SIGTERM
from subprocess import CalledProcessError, Popen, TimeoutExpired, check_output, run
from time import monotonic, sleep
import sys


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/'scripts'))
from s19_replay_memory import replay_pressure, wait_for_replay_memory
from run_s19_serial_queue import S03_COOPERATIVE_CAPS, S03_OVERLAP_PEER_CAPS

SUITE = ROOT/'artifacts/orca_benchmark_suite'
RUNS = SUITE/'S19/cube/S02_repeats'
R01_PROGRESS = SUITE/'S19/ball/S17_R01/phase_progress.json'
UNIT = 'dexmv-s19-s02-half-gain-isolated.service'
CONTROL_UNIT = 'dexmv-s19-s02-controls-isolated.service'
HOLDOUT_UNIT = 'dexmv-s19-s02-control-holdouts-isolated.service'
REPEAT_UNIT = 'dexmv-s19-s02-repeat-isolated.service'
REPEAT_QUEUE_UNIT = 'dexmv-s02-repeat-queue.service'
QUEUE = 'dexmv-s19-serial-queue.service'
SOFT_UNIT = 'dexmv-s19-s12-batch-probe.service'
SHARED_GATE_PEERS = {
    'dexmv-s19-s05-validation-bank.service': 1024*1024**2,
    'dexmv-s19-s06-historical-mapping.service': 1472*1024**2,
    'dexmv-s19-s15-early-repeat.service': 1536*1024**2,
    'dexmv-s19-s16-compact-nominal.service': 704*1024**2,
}
PEERS = {**S03_COOPERATIVE_CAPS, SOFT_UNIT: S03_OVERLAP_PEER_CAPS[SOFT_UNIT], **SHARED_GATE_PEERS}
CAP_BYTES = 1664*1024**2
CONTROL_CAP_BYTES = 1920*1024**2
HOLDOUT_CAP_BYTES = 1792*1024**2
DESKTOP_KIB = 2304*1024
PRESSURE_HEADROOM_KIB = 768*1024
RUNNER = SUITE/'S17/F01_registered/reproduction/python_cpu'
S02_PROTOCOL = SUITE/'S02/protocol.json'
CUBE_EVALUATOR = ROOT/'scripts/evaluate_s19_cube.py'
SINGLE_DECODE = '--single-decode-contact-audit'
CONTACT_PROBE_POLICY = RUNS/'s1004/recovery_R1'
CASE_BATCH_SIZE = 40
CONTROL_ARMS = ('pure', 'guided', 'linear', 'unrefined')
CONDITIONS = ('B0_nominal', 'B1_position', 'B2_yaw', 'B3_friction', 'B4_mass', 'B5_push')


def host_memory():
    meminfo = Path('/proc/meminfo').read_text().splitlines()
    available = next(int(row.split()[1]) for row in meminfo if row.startswith('MemAvailable:'))
    pressure = next(row for row in Path('/proc/pressure/memory').read_text().splitlines()
                    if row.startswith('full '))
    return available, float(pressure.split()[1].split('=')[1])


def active_experiments():
    lines = check_output(['systemctl', '--user', 'list-units', 'dexmv-s19-*.service',
                          '--state=running,activating', '--no-legend', '--plain'], text=True)
    return {line.split()[0] for line in lines.splitlines() if line.split()}


def admission(group, cap, *, units=None, waiting=()):
    if units is None:
        units = active_experiments()
    blockers = units-{group.name, QUEUE, *PEERS}
    if blockers:
        return False, f'waiting for {", ".join(sorted(blockers))}'
    report = loads(R01_PROGRESS.read_text())
    if report['expected'] != 6 or report['verified'] != 6 or report['incomplete']:
        return False, 'waiting for all six registered R01 pairs'

    pending_growth = 0
    try:
        for name in sorted(units & PEERS.keys()):
            peer = group.with_name(name)
            limit = int((peer/'memory.max').read_text())
            if not 0 < limit <= PEERS[name] or (peer/'memory.swap.max').read_text().strip() != '0':
                return False, f'{name} is outside its bounded zero-swap allocation'
            if name in waiting:
                continue
            pages = dict(row.split() for row in (peer/'memory.stat').read_text().splitlines())
            resident = sum(int(pages[key]) for key in ('anon', 'kernel', 'shmem'))
            pending_growth += max(0, limit-resident)//1024
    except (FileNotFoundError, ValueError, KeyError):
        return False, 'an active replay is releasing its allocation'
    available, pressure = host_memory()
    required = DESKTOP_KIB+cap//1024+pending_growth
    return (available >= required and pressure < .12,
            f'available={available} KiB required={required} KiB, peer_growth={pending_growth} KiB, pressure={pressure}')


def gate_owned_by_bounded_peer(gate, group):
    lock = gate.stat()
    identity = f'{major(lock.st_dev):02x}:{minor(lock.st_dev):02x}:{lock.st_ino}'
    try:
        owners = {row[4] for line in Path('/proc/locks').read_text().splitlines()
                  if len(row := line.split()) == 8 and row[1:4] == ['FLOCK', 'ADVISORY', 'WRITE']
                  and row[5] == identity}
    except PermissionError:
        return False
    if not owners:
        return False
    for name, cap in SHARED_GATE_PEERS.items():
        sibling = group.with_name(name)
        try:
            if (owners.intersection((sibling/'cgroup.procs').read_text().split())
                    and 0 < int((sibling/'memory.max').read_text()) <= cap
                    and (sibling/'memory.swap.max').read_text().strip() == '0'):
                return True
        except (FileNotFoundError, ValueError):
            continue
    return False


def wait_with_bounded_peers(directory, group, cap):
    directory.mkdir(parents=True, exist_ok=True)
    gate = directory/'admission.lock'
    stable, previous = 0, None
    with gate.open('a') as lock:
        while True:
            try:
                flock(lock, LOCK_EX | LOCK_NB)
                own_gate = True
            except BlockingIOError:
                own_gate = False
            try:
                allowed = own_gate or gate_owned_by_bounded_peer(gate, group)
                # Charge every active peer's full remaining growth when sharing
                # the gate, even if that peer is currently between batches.
                ready, status = admission(group, cap)
                ready = ready and allowed
                status += f', admission_gate={allowed}'
                stable = stable+1 if ready else 0
                if ready or status != previous:
                    print(f'S02 admission: {status}', flush=True)
                previous = status
                if stable >= 3:
                    return
            finally:
                if own_gate:
                    flock(lock, LOCK_UN)
            sleep(5 if ready else 25)


def publish():
    run([RUNNER, ROOT/'scripts/report_s19_s02.py', '--output', RUNS/'cube_matrix.json'], cwd=ROOT, check=True)


def evaluate(seed=1003):
    seed_run = RUNS/f's{seed}'
    output = seed_run/'heldout_recovery_R1_half_gain'
    replay(seed_run/'recovery_R1', output, [163840], ['B0_nominal'], residual_gain=.5)
    completed = loads((output/'complete.json').read_text())
    if completed['evaluations'] != 1 or completed['episodes'] != 200:
        raise ValueError('The pending S02 half-gain panel has an unexpected population')
    publish()


def train_seed(seed, arms):
    run([RUNNER, ROOT/'scripts/run_s19_cube_matrix.py', '--suite', 'S02', '--seeds', str(seed),
         '--reference', SUITE/'S19/cube/map_R1/recovery_reference.npz', '--output', RUNS,
         '--arms', *arms, '--workers', '1', '--retry-interrupted'],
        cwd=ROOT, check=True)
    publish()


def contact_audit_proof():
    physics = ('orca_s03_contact_audit.py', 'orca_suite_env.py', 'orca_native_physics.py',
               'orca_contact_forces.py', 'orca_matched_env.py')
    sources = (CUBE_EVALUATOR, S02_PROTOCOL, CONTACT_PROBE_POLICY/'run_config.json',
               CONTACT_PROBE_POLICY/'step_000163840/params.pkl', *(ROOT/'scripts'/name for name in physics))
    key = sha256(b''.join(source.read_bytes() for source in sources)).hexdigest()
    return RUNS/'contact_audit_validation'/key/'proof.json'


def validate_contact_audit():
    import numpy as np
    from report_s19_s02 import initial_states

    receipt = contact_audit_proof()
    if receipt.is_file():
        return
    protocol = loads(S02_PROTOCOL.read_text())
    step, seeds = protocol['training_steps'], protocol['test_seeds'][:8]
    original, optimized = (receipt.parent/name for name in ('original', 'single_decode'))
    checked = dict(conditions=list(CONDITIONS), seeds=seeds, step=step)
    timings = {}
    try:
        for output, options in ((original, ()), (optimized, (SINGLE_DECODE,))):
            run([RUNNER, CUBE_EVALUATOR, '--run', str(CONTACT_PROBE_POLICY.relative_to(ROOT)), '--output', output,
                 '--steps', str(step), '--seed-start', str(seeds[0]), '--count', str(len(seeds)),
                 '--benchmarks', *CONDITIONS, '--save-initial-states', '--resume', *options], cwd=ROOT, check=True)
            proof = loads((output/'complete.json').read_text())
            if proof['evaluations'] != len(CONDITIONS) or proof['episodes'] != len(CONDITIONS)*len(seeds):
                raise ValueError(f'Unexpected contact audit population: {output}')
            with (output/'metrics.csv').open() as stream:
                timings[output.name] = {row['benchmark']: float(row['elapsed_sec']) for row in DictReader(stream)}
            if set(timings[output.name]) != set(CONDITIONS):
                raise ValueError(f'Incomplete contact audit timings: {output}')
        for condition in CONDITIONS:
            name = f'{condition}_step_{step:09d}'
            if (original/f'{name}.json').read_bytes() != (optimized/f'{name}.json').read_bytes():
                raise ValueError(f'Optimized contact audit changed episode evidence: {condition}')
            np.testing.assert_array_equal(initial_states(original/f'{name}_initial.npz', seeds),
                                          initial_states(optimized/f'{name}_initial.npz', seeds))
        checked['equivalent'] = True
        checked['seconds_by_condition'] = timings
        checked['faster'] = sum(timings[optimized.name].values()) < sum(timings[original.name].values())
    except (OSError, KeyError, ValueError, AssertionError, CalledProcessError) as error:
        checked.update(equivalent=False, error=str(error))
    receipt.parent.mkdir(parents=True, exist_ok=True)
    temporary = receipt.with_suffix('.tmp')
    temporary.write_text(dumps(checked, indent=2)+'\n')
    temporary.replace(receipt)
    print('S02 contact audit equivalence:', checked, flush=True)


def case_batch_proof():
    probes = (('recovery_R1', 'B5_push'), ('pure', 'B0_nominal'))
    baseline = RUNS/'s1004'
    evidence = [path for arm, scene in probes for path in (
        baseline/f'heldout_{arm}'/f'{scene}_step_000163840.json', baseline/arm/'run_config.json',
        baseline/arm/'step_000163840/params.pkl')]
    if any(not path.is_file() for path in evidence):
        return None, probes
    sources = [ROOT/'scripts'/name for name in (
        'evaluate_s19_cube.py', 's19_cube_replay_batches.py', 'run_orca_suite_job.py', 'orca_suite_env.py',
        'orca_native_physics.py', 'orca_contact_forces.py', 'orca_matched_env.py', 's19_fixed_tasks.py',
        'train_orca_matched.py', 'train_orca_comparison.py')]
    key = sha256(str(CASE_BATCH_SIZE).encode()+b''.join(path.read_bytes() for path in
                 (S02_PROTOCOL, *evidence, *sources))).hexdigest()
    return RUNS/'case_batch_validation'/key/'proof.json', probes


def validate_case_batches():
    import numpy as np
    from report_s19_s02 import ARCHIVE, initial_states, load_json

    receipt, probes = case_batch_proof()
    if receipt is None:
        return False
    if receipt.is_file():
        return load_json(receipt)['equivalent']
    protocol = loads(S02_PROTOCOL.read_text())
    step, seeds = protocol['training_steps'], protocol['test_seeds']
    sample = seeds[:2*CASE_BATCH_SIZE]
    report = dict(batch_size=CASE_BATCH_SIZE, seed_count=len(sample), probes={}, equivalent=False)
    try:
        for arm, scene in probes:
            policy = RUNS/'s1004'/arm
            stock = policy.parent/f'heldout_{arm}'
            output = receipt.parent/arm
            panel = f'{scene}_step_{step:09d}'
            run([RUNNER, CUBE_EVALUATOR, '--run', str(policy.relative_to(ROOT)), '--output', output,
                 '--steps', str(step), '--seed-start', str(sample[0]), '--count', str(len(sample)),
                 '--benchmarks', scene, '--case-batch-size', str(CASE_BATCH_SIZE),
                 '--save-initial-states', '--resume'], cwd=ROOT, check=True)
            actual = load_json(output/f'{panel}.json')
            expected = load_json(stock/f'{panel}.json')[:len(sample)]
            if actual != expected or [row['seed'] for row in actual] != sample:
                raise ValueError(f'Case batches changed the archived {arm} episodes in {scene}')
            anchor = ARCHIVE/'eval'/scene/'residual_s1001/step_000000000/initial_states.npz'
            np.testing.assert_allclose(initial_states(output/f'{panel}_initial.npz', sample),
                                       initial_states(anchor, seeds)[:len(sample)], atol=2e-7, rtol=0.)
            report['probes'][arm] = scene
        report['equivalent'] = True
    except (OSError, KeyError, ValueError, AssertionError, CalledProcessError) as error:
        report['error'] = str(error)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    temporary = receipt.with_suffix('.tmp')
    temporary.write_text(dumps(report, indent=2)+'\n')
    temporary.replace(receipt)
    print('S02 case batch equivalence:', report, flush=True)
    return report['equivalent']


def replay(policy, output, steps, conditions, *, residual_gain=1., save_initial=False):
    from report_s19_s02 import ARCHIVE, completed_points, initial_states, load_json

    protocol_path = output/'protocol.json'
    manifest = load_json(protocol_path) if protocol_path.is_file() else None
    if save_initial is None:
        save_initial = True if manifest is None else manifest.get('save_initial_states', False)
    if (output/'complete.json').is_file():
        seeds = load_json(S02_PROTOCOL)['test_seeds']
        anchors = {condition: initial_states(
            ARCHIVE/'eval'/condition/'residual_s1001/step_000000000/initial_states.npz', seeds)
            for condition in conditions}
        if manifest is None or bool(manifest.get('save_initial_states')) != save_initial:
            raise ValueError(f'Unexpected initial-state evidence for the completed panel: {output}')
        verified = completed_points(output, steps, conditions, seeds, residual_gain=residual_gain,
                                    reset_anchors=anchors, expected_run=policy)
        if len(verified) != len(steps)*len(conditions):
            raise ValueError(f'The completed S02 panel is missing scores: {output}')
        return
    options = ['--save-initial-states'] if save_initial else []
    batch_receipt, _ = case_batch_proof()
    use_batches = (batch_receipt is not None and batch_receipt.is_file() and load_json(batch_receipt)['equivalent']
                   and (manifest is None or 'contact_audit_source_sha256' not in manifest))
    if use_batches:
        options.extend(('--case-batch-size', str(CASE_BATCH_SIZE)))
    elif manifest is None:
        receipt = contact_audit_proof()
        validation = load_json(receipt) if receipt.is_file() else {}
        if validation.get('equivalent') and validation.get('faster'):
            options.append(SINGLE_DECODE)
    run([RUNNER, CUBE_EVALUATOR, '--run', str(policy.relative_to(ROOT)),
         '--output', str(output.relative_to(ROOT)), '--seed-start', '40000', '--count', '200',
         '--resume', '--steps', *map(str, steps), '--benchmarks', *conditions,
         '--residual-gain', str(residual_gain), *options], cwd=ROOT, check=True)


def control_holdouts(seed=1003, arms=CONTROL_ARMS):
    protocol = loads(S02_PROTOCOL.read_text())
    budget = protocol['training_steps']
    seed_run = RUNS/f's{seed}'
    for arm in arms:
        completed = loads((seed_run/arm/'summary.json').read_text())
        if (completed['status'], completed['final_step']) != ('completed', budget):
            raise ValueError(f'S02 {arm} is missing its registered final checkpoint')
    for arm in arms:
        replay(seed_run/arm, seed_run/f'heldout_{arm}', [budget], list(CONDITIONS), save_initial=None)
        replay(seed_run/arm, seed_run/f'heldout_{arm}_nominal_curve_start',
               list(range(0, budget, 40960)), ['B0_nominal'], save_initial=True)
        publish()


def repeat_seed(seed):
    if seed not in loads(S02_PROTOCOL.read_text())['train_seeds']:
        raise ValueError(f'S02 seed {seed} is outside the registered training seeds')
    if seed > 1004 and not validate_case_batches():
        validate_contact_audit()
    pair = ('original', 'recovery_R1')
    train_seed(seed, pair)
    control_holdouts(seed, pair)
    evaluate(seed)
    train_seed(seed, CONTROL_ARMS)
    control_holdouts(seed)


def reported_seed_complete(report, seed):
    key = str(seed)
    curves = report['independent_nominal_curves']
    if key not in report['half_gain_counts'] or any(
            not curves[arm].get(key, {}).get('complete') for arm in ('original', 'recovery_R1', *CONTROL_ARMS)):
        return False
    return all(seed in report['cpu_matched'][arm][condition]['training_seeds']
               for arm in ('original', *CONTROL_ARMS) for condition in CONDITIONS)


def repeat_admission(target):
    units = active_experiments()
    if REPEAT_UNIT in units:
        return False, 'waiting for the active S02 worker'
    if not units & S03_COOPERATIVE_CAPS.keys():
        s03_report = RUNS.parent/'s03_verified_progress.json'
        if not loads(s03_report.read_text())['complete']:
            return False, 'allowing the remaining S03 controls to take the next slot'
    return admission(target, CONTROL_CAP_BYTES, units=units)


def queued_repeat_can_start(group):
    events = group.with_name(REPEAT_QUEUE_UNIT)/'cgroup.events'
    try:
        if 'populated 1' not in events.read_text().splitlines():
            return False
    except FileNotFoundError:
        return False
    return repeat_admission(group.with_name(REPEAT_UNIT))[0]


def repeat_queue(audit=False):
    seeds = loads(S02_PROTOCOL.read_text())['train_seeds']
    report_file = RUNS/'cube_matrix.json'
    if audit:
        report = loads(report_file.read_text())
        for seed in seeds:
            print(seed, 'verified' if reported_seed_complete(report, seed) else 'pending')
        return
    name = Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1]
    group = Path('/sys/fs/cgroup')/name.lstrip('/')
    if group.name != REPEAT_QUEUE_UNIT:
        raise ValueError('S02 continuation requires its dedicated scheduling service')
    target = group.with_name(REPEAT_UNIT)
    for seed in seeds:
        previous = None
        while True:
            if reported_seed_complete(loads(report_file.read_text()), seed):
                print(f'S02 verified seed {seed}', flush=True)
                break
            ready, status = repeat_admission(target)
            if status != previous:
                print(f'S02 seed {seed}: {status}', flush=True)
                previous = status
            if not ready:
                sleep(25)
                continue
            output = RUNS/f'queue_s{seed}_overlap_20261128.log'
            command = ['systemd-run', '--user', '--wait', '--collect', f'--unit={REPEAT_UNIT}',
                       f'--working-directory={ROOT}', f'--property=MemoryMax={CONTROL_CAP_BYTES}',
                       f'--property=MemoryHigh={CONTROL_CAP_BYTES-128*1024**2}', '--property=MemorySwapMax=0',
                       '--property=Nice=5', f'--property=StandardOutput=append:{output}',
                       f'--property=StandardError=append:{output}', '--', str(RUNNER), __file__,
                       '--repeat-seed', str(seed)]
            code = run(command, cwd=ROOT, check=False).returncode
            if code == EX_TEMPFAIL or (code and REPEAT_UNIT in active_experiments()):
                sleep(25)
                continue
            if code or not reported_seed_complete(loads(report_file.read_text()), seed):
                raise RuntimeError(f'S02 seed {seed} exited with {code} before verified completion')


def main(unit, cap, *action):
    name = Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1]
    group = Path('/sys/fs/cgroup')/name.lstrip('/')
    if (group.name != unit or int((group/'memory.max').read_text()) != cap
            or (group/'memory.swap.max').read_text().strip() != '0'):
        raise ValueError('S02 requires its own memory-capped zero-swap service')

    directory = Path(__file__).parent/'replay_admission'
    if unit == REPEAT_UNIT:
        wait_with_bounded_peers(directory, group, cap)
    else:
        wait_for_replay_memory(directory, unit, PEERS,
                               lambda waiting: admission(group, cap, waiting=waiting), 'S02 admission')

    worker = Popen([RUNNER, __file__, *action], cwd=ROOT, start_new_session=True)
    pressure_since = None
    try:
        while worker.poll() is None:
            available, pressure = host_memory()
            used = int((group/'memory.current').read_text())
            pressure_since, must_yield = replay_pressure(
                available, pressure, used, pressure_since, monotonic(), reserve_kib=DESKTOP_KIB,
                headroom_kib=PRESSURE_HEADROOM_KIB, cap_bytes=cap, low_headroom_pressure=.20)
            if must_yield:
                print(f'S02 yielding with {available} KiB available, pressure {pressure}, usage {used} bytes', flush=True)
                return EX_TEMPFAIL
            sleep(.25)
        return worker.returncode
    finally:
        if worker.poll() is None:
            with suppress(ProcessLookupError):
                killpg(worker.pid, SIGTERM)
            try:
                worker.wait(timeout=3)
            except TimeoutExpired:
                with suppress(ProcessLookupError):
                    killpg(worker.pid, SIGKILL)
                worker.wait()
        print('S02 cgroup peak bytes', (group/'memory.peak').read_text().strip(), flush=True)
        print((group/'memory.events').read_text(), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--evaluate']:
        evaluate()
    elif sys.argv[1:] == ['--train-controls']:
        train_seed(1003, CONTROL_ARMS)
    elif sys.argv[1:] == ['--evaluate-controls']:
        control_holdouts()
    elif sys.argv[1:] == ['--controls']:
        raise SystemExit(main(CONTROL_UNIT, CONTROL_CAP_BYTES, '--train-controls'))
    elif sys.argv[1:] == ['--control-holdouts']:
        raise SystemExit(main(HOLDOUT_UNIT, HOLDOUT_CAP_BYTES, '--evaluate-controls'))
    elif sys.argv[1:] == ['--queue-repeats']:
        repeat_queue()
    elif sys.argv[1:] == ['--audit-repeat-queue']:
        repeat_queue(audit=True)
    elif len(sys.argv) == 3 and sys.argv[1] == '--repeat-seed':
        raise SystemExit(main(REPEAT_UNIT, CONTROL_CAP_BYTES, '--run-repeat-seed', sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == '--run-repeat-seed':
        repeat_seed(int(sys.argv[2]))
    elif not sys.argv[1:]:
        raise SystemExit(main(UNIT, CAP_BYTES, '--evaluate'))
    else:
        raise ValueError('Unexpected S02 replay options')
