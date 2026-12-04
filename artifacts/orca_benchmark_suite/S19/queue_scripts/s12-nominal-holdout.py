"""Evaluate the frozen S12 holdouts with a host memory guard."""

from os import EX_TEMPFAIL, killpg
from json import loads
from pathlib import Path
from signal import SIGKILL, SIGTERM
from subprocess import Popen, TimeoutExpired, check_output, run
import sys
from time import monotonic, sleep, time

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/'scripts'))
from s19_replay_memory import REPLAY_WATCHDOG_MARGIN_BYTES, replay_pressure, replay_waiter, wait_for_replay_memory
from run_s19_serial_queue import S03_COOPERATIVE_CAPS

RUNNER = ROOT/'artifacts/orca_benchmark_suite/S17/F01_registered/reproduction/python_cpu'
UNIT = 'dexmv-s19-s12-batch-probe.service'
CAP = 1280*1024**2
TRANSFER_CAP = 896*1024**2
LEAN_TRANSFER_CAP = 448*1024**2
FINE_SCENE_CAP = 352*1024**2
FINE_PREVIEW_CAP = 384*1024**2
FINE_RESUME_CAP = 576*1024**2
NATIVE_SPOT_CAP = 768*1024**2
WATCHDOG_LIMIT = CAP - REPLAY_WATCHDOG_MARGIN_BYTES
DESKTOP = 2304*1024
TRANSFER_START_DESKTOP = 2176*1024
PRESSURE = .25
PRESSURE_HEADROOM = 768*1024
RECHECK_MEMORY = 42
S03_UNIT = 'dexmv-s19-s03-verified-isolated.service'
S02_REPEAT_UNIT = 'dexmv-s19-s02-repeat-isolated.service'
S02_QUEUE_UNIT = 'dexmv-s02-repeat-queue.service'
S02_CAPS = {
    'dexmv-s19-s02-control-holdouts-isolated.service': 1792*1024**2,
    S02_REPEAT_UNIT: 1920*1024**2,
}
ADMISSION_DIRECTORY = Path(__file__).parent/'replay_admission'
HANDOFF_SECONDS = 90
HANDOFF_DEADLINE = ADMISSION_DIRECTORY/'s12-cube-handoff.deadline'
S03_STARTUP_DEADLINE = ADMISSION_DIRECTORY/'s03-startup-grace.deadline'
R01_UNIT = 'dexmv-s19-r01-phase-overlap.service'
R01_REPLAY_CAP = 1536*1024**2
R01_REPORT = ROOT/'artifacts/orca_benchmark_suite/S19/ball/S17_R01/phase_progress.json'
S03_REPORT = ROOT/'artifacts/orca_benchmark_suite/S19/cube/s03_verified_progress.json'
S02_REPORT = S03_REPORT.parent/'S02_repeats/cube_matrix.json'
TRANSFER_PEERS = {
    'dexmv-s19-s13-e1-bounded.service': 1408*1024**2,
    'dexmv-s19-s05-mount-training.service': 1728*1024**2,
    'dexmv-s19-s06-historical-mapping.service': 1472*1024**2,
    'dexmv-s19-s15-early-repeat.service': 1536*1024**2,
    'dexmv-s19-s16-compact-nominal.service': 704*1024**2,
}
SOFT_BC_BATCH = ROOT/'artifacts/orca_benchmark_suite/S19/S12/heldout/soft5kpa/guided_s25211/step_000000000/batches/seed_262000'
SOFT_BC_QUALIFICATION = SOFT_BC_BATCH.parents[5]/'replay_profile_20261203/lean_soft5kpa_bc_start_cpu_parity.json'
GUIDED_END_QUALIFICATION = SOFT_BC_QUALIFICATION.with_name('lean_position5mm_guided_batch_cpu_parity.json')
SOFT_GUIDED_END_BATCH = SOFT_BC_BATCH.parents[2]/'step_000051200/batches/seed_262000'
SOFT_GUIDED_END_PARITY = SOFT_BC_QUALIFICATION.with_name('lean_soft5kpa_guided_end_direct_parity.json')
STIFF_PPO_PANEL = SOFT_BC_BATCH.parents[5]/'heldout/stiff20kpa/ppo_s25211/step_000051200'
STIFF_PPO_FIRST_BATCH = STIFF_PPO_PANEL/'batches/seed_263000'
STIFF_PPO_PARITY = SOFT_BC_QUALIFICATION.with_name('lean_stiff20kpa_ppo_end_cpu_parity.json')
STIFF_BC_PREVIEW = STIFF_PPO_PARITY.parent/'stiff20kpa_guided_start_combination_preview'
STIFF_BC_PANEL = STIFF_PPO_PANEL.parents[1]/'guided_s25211/step_000000000'
STIFF_GUIDED_END_PREVIEW = STIFF_PPO_PARITY.parent/'stiff20kpa_guided_end_combination_preview'
STIFF_GUIDED_END_PANEL = STIFF_BC_PANEL.with_name('step_000051200')
STIFF_BC_QUEUE = 's19-s12-stiff-bc-preview-queue.service'
STIFF_GUIDED_END_QUEUE = 's19-s12-stiff-guided-end-queue.service'
STIFF_RESIDUAL_QUEUE = 's19-s12-stiff-residual-pair-queue.service'
FINE_TRANSFER_QUEUE = 's19-s12-fine-transfer-queue.service'


def memory():
    available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    full = next(line for line in Path('/proc/pressure/memory').read_text().splitlines()
                if line.startswith('full '))
    return available, float(full.split()[1].split('=')[1])


def resident_bytes(group):
    pages = dict(line.split() for line in (group/'memory.stat').read_text().splitlines())
    return sum(int(pages[key]) for key in ('anon', 'shmem', 'kernel'))


def transfer_admission(cap, shared_admission):
    ready, status = shared_admission(cap//1024**2, DESKTOP, TRANSFER_PEERS)
    if ready:
        return ready, status
    # A small allowance applies to the predicted simultaneous growth. The
    # replay still yields at the original 2,304 MiB live desktop floor.
    ready, adjusted = shared_admission(cap//1024**2, TRANSFER_START_DESKTOP, TRANSFER_PEERS)
    return ready, f'{adjusted} transfer_start_reserve=2176MiB' if ready else status


def allow_cube_handoff(group):
    active = running_experiments()
    if active-{UNIT, S03_UNIT, S02_REPEAT_UNIT, 'dexmv-s19-serial-queue.service'}:
        return False
    available, pressure = memory()
    if pressure >= .12:
        return False
    try:
        limit = S02_CAPS[S02_REPEAT_UNIT]
        if S02_REPEAT_UNIT in active:
            cube = group.with_name(S02_REPEAT_UNIT)
            if (not replay_waiter(ADMISSION_DIRECTORY, S02_REPEAT_UNIT)
                    or int((cube/'memory.max').read_text()) != limit
                    or (cube/'memory.swap.max').read_text().strip() != '0'):
                return False
        else:
            queue = group.with_name(S02_QUEUE_UNIT)
            events = dict(line.split() for line in (queue/'cgroup.events').read_text().splitlines())
            if events.get('populated') != '1':
                return False
            if S03_UNIT not in active and not loads(S03_REPORT.read_text())['complete']:
                return False
            coverage = loads(S02_REPORT.read_text())['coverage']
            repeat_work = ('training_runs', 'independent_nominal_curves', 'matched_terminal_panels',
                           'half_gain_nominal_panels')
            if all(coverage[key]['verified'] == coverage[key]['expected'] for key in repeat_work):
                return False
        required = DESKTOP+limit//1024
        if S03_UNIT in active:
            s03 = group.with_name(S03_UNIT)
            remaining = max(0, int((s03/'memory.max').read_text())-resident_bytes(s03))
            required += remaining//1024
        return available+resident_bytes(group)//1024 >= required
    except (OSError, ValueError, KeyError):
        return False


def record_cube_handoff():
    temporary = HANDOFF_DEADLINE.with_suffix('.tmp')
    temporary.write_text(f'{time()+HANDOFF_SECONDS}\n')
    temporary.replace(HANDOFF_DEADLINE)


def replay(first_nominal, first_transfer=False):
    from run_s19_s12 import OUTPUT, STEPS, TRAINED, audit_heldout, frozen, mapping, panel, position_start_panels

    study, historical, anchors = frozen()
    reference, costs = mapping()
    condition = 'nominal'
    seed = study['train_seeds'][0]
    arms = TRAINED if first_nominal else ('recovery_R1',)
    steps = STEPS if first_nominal else (0,)
    path = next(line[3:] for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::'))
    group = Path('/sys/fs/cgroup')/path.lstrip('/')
    if first_nominal or first_transfer:
        audit_heldout(study, historical, anchors, costs, reference)
    if first_transfer:
        sys.path.insert(0, str(Path(__file__).with_name('runtime')))
        from staged_s05_overlap import mount_training_ready, s12_checkpoint_handoff_ready

        if s12_checkpoint_handoff_ready():
            print('S12 releasing the next transfer batch after the paired position starts for S05', flush=True)
            return EX_TEMPFAIL
        if mount_training_ready(after_exit=(UNIT,)):
            print('S12 releasing the next committed replay slot for S05 training', flush=True)
            return EX_TEMPFAIL
        if ((SOFT_GUIDED_END_BATCH/'qualified_runtime.json').is_file()
                and not SOFT_GUIDED_END_PARITY.is_file()):
            from qualify_s19_s12_transfer_replay import compare_transferred_first_case

            compare_transferred_first_case(SOFT_GUIDED_END_BATCH, SOFT_GUIDED_END_PARITY, cpu_only=True)
            return RECHECK_MEMORY
        for condition, options in study['conditions'].items():
            if condition == 'nominal':
                continue
            jobs = [(f'{arm}_s{seed}', step) for arm in ('ppo', 'guided', 'residual', 'recovery_R1')
                    for step in ((0, STEPS[-1]) if arm == 'guided' else (STEPS[-1],))]
            jobs.extend((label, step) for scene, step, label in position_start_panels(study) if scene == condition)
            for label, step in jobs:
                training = OUTPUT/'training'/label
                mapped = reference if label == f'recovery_R1_s{seed}' else None
                summary = OUTPUT/'heldout'/condition/label/f'step_{step:09d}'/'summary.json'
                if summary.is_file():
                    continue
                if condition == 'fine' and label != f'ppo_s{seed}':
                    preview = fine_preview(summary.parent)
                    if (preview/'seed_264000/summary.json').is_file():
                        from qualify_s19_s12_transfer_replay import finish_policy_preview

                        print(f'S12 native allocation confirming the prepared fine {label} panel', flush=True)
                        finish_policy_preview(preview)
                        return RECHECK_MEMORY
                    if fine_transfer_handoff_ready(group, summary.parent):
                        print(f'S12 yielding the fine {label} allocation to the prepared replay queue', flush=True)
                        return EX_TEMPFAIL
                if condition == 'stiff20kpa' and label in ('residual_s25211', 'recovery_R1_s25211'):
                    preview = stiff_residual_preview(label)
                    if stiff_bc_preview_ready(preview):
                        from qualify_s19_s12_transfer_replay import finish_policy_preview

                        print(f'S12 native allocation confirming the prepared {label} panel', flush=True)
                        finish_policy_preview(preview)
                        return RECHECK_MEMORY
                    first_batch = summary.parent/'batches/seed_263000'
                    if ((first_batch/'summary.json').is_file()
                            and not (first_batch/'qualified_runtime.json').exists()
                            and stiff_residual_native_handoff_ready(label, group)):
                        print(f'S12 yielding the next {label} batch to the admitted qualified replay', flush=True)
                        return EX_TEMPFAIL
                if not (training/'summary.json').is_file():
                    raise ValueError(f'S12 replay requires completed training at {training}')
                result = panel(training, label, step, condition, options['seeds'], anchors[condition],
                               1, mapped, batch_limit=1, minimum_memory=DESKTOP,
                               preserve_worker_count=True, resumable_evaluation=True, cpu_only=True)
                if result is not None:
                    audit_heldout(study, historical, anchors, costs, reference)
                return RECHECK_MEMORY
        return 0
    for step in steps:
        for arm in arms:
            label = f'{arm}_s{seed}'
            training = OUTPUT/'training'/label
            if not (training/'summary.json').is_file():
                raise ValueError(f'S12 replay requires completed training at {training}')
            mapped = reference if arm == 'recovery_R1' else None
            summary = OUTPUT/'heldout'/condition/label/f'step_{step:09d}'/'summary.json'
            already_complete = summary.is_file()
            result = panel(training, label, step, condition, study['conditions'][condition]['seeds'],
                           anchors[condition], 2, mapped, batch_limit=1,
                           minimum_memory=DESKTOP, resumable_evaluation=True)
            if first_nominal and not already_complete:
                if result is not None:
                    audit_heldout(study, historical, anchors, costs, reference)
                    if allow_cube_handoff(group):
                        record_cube_handoff()
                        print(f'S12 yielding to waiting S02 after committing {label} at {step}', flush=True)
                        return EX_TEMPFAIL
                return RECHECK_MEMORY


def running_experiments():
    services = check_output(['systemctl', '--user', 'list-units', 'dexmv-s19-*.service',
                             '--state=running,activating', '--no-legend', '--plain'], text=True)
    return {line.split()[0] for line in services.splitlines() if line.split()}


def admission(group, waiting=()):
    if S03_UNIT in waiting:
        try:
            if float(S03_STARTUP_DEADLINE.read_text()) > time():
                return False, 'S03 has priority while restoring its replay worker'
        except (OSError, ValueError):
            pass
    if HANDOFF_DEADLINE.is_file():
        try:
            remaining = float(HANDOFF_DEADLINE.read_text())-time()
            if 0 < remaining <= HANDOFF_SECONDS:
                return False, 'S02 has priority during the checkpoint handoff'
        except (OSError, ValueError):
            pass
    active = running_experiments()
    peers = {R01_UNIT, *S03_COOPERATIVE_CAPS, *S02_CAPS}
    blockers = active-{UNIT, 'dexmv-s19-serial-queue.service'}-peers
    if blockers:
        return False, f'active experiments: {", ".join(sorted(blockers))}'
    growth = 0
    try:
        for unit in sorted(active & peers):
            worker = group.with_name(unit)
            limit = int((worker/'memory.max').read_text())
            if unit in S02_CAPS and (limit > S02_CAPS[unit] or (worker/'memory.swap.max').read_text().strip() != '0'):
                return False, 'S02 is outside its bounded zero-swap allocation'
            if unit in S03_COOPERATIVE_CAPS and (limit > S03_COOPERATIVE_CAPS[unit]
                    or (worker/'memory.swap.max').read_text().strip() != '0'):
                return False, 'S03 is outside its bounded zero-swap allocation'
            if unit == R01_UNIT:
                if limit > R01_REPLAY_CAP or not R01_REPORT.is_file():
                    return False, 'R01 retains its training allocation'
                report = loads(R01_REPORT.read_text())
                verified = report.get('paired', {})
                if not {'bc_base', 'bc_push'} <= verified.keys():
                    return False, 'R01 has unfinished online training'
            if unit not in waiting:
                growth += max(0, limit-resident_bytes(worker))//1024
    except (FileNotFoundError, ValueError, KeyError):
        return False, 'A companion replay is handing off to another worker'
    available, pressure = memory()
    # The watchdog releases the batch before the hard limit, leaving headroom for shutdown.
    required = DESKTOP+WATCHDOG_LIMIT//1024+growth
    return available >= required and pressure < .12, f'{available=}, {required=}, {growth=}, {pressure=}'


def guard(first_nominal, first_transfer=False, *, lean_soft_bc=None):
    path = next(line[3:] for line in Path('/proc/self/cgroup').read_text().splitlines()
                if line.startswith('0::'))
    group = Path('/sys/fs/cgroup')/path.lstrip('/')
    cap = int((group/'memory.max').read_text())
    allowed = (CAP, TRANSFER_CAP) if first_transfer else (CAP,)
    if lean_soft_bc is not None:
        native_spot = lean_soft_bc in ('native-end', 'stiff-bc-confirm', 'stiff-guided-end-confirm',
                                      'stiff-residual-confirm', 'fine-confirm')
        allowed = (NATIVE_SPOT_CAP,) if native_spot else (LEAN_TRANSFER_CAP,)
        if lean_soft_bc == 'fine-scene-compact':
            allowed = (FINE_SCENE_CAP,)
        elif lean_soft_bc == 'fine-preview-compact':
            allowed = (FINE_PREVIEW_CAP,)
        elif lean_soft_bc == 'fine-preview':
            allowed = (FINE_RESUME_CAP,)
    if (group.name != UNIT or cap not in allowed
            or (group/'memory.swap.max').read_text().strip() != '0'):
        raise RuntimeError('S12 replay must use the dedicated zero-swap limit')
    command = [str(RUNNER), __file__, '--batch']
    if first_nominal:
        command.append('--first-nominal')
    if first_transfer or lean_soft_bc is not None:
        sys.path.insert(0, str(Path(__file__).with_name('runtime')))
        from s13_e1_bounded import checkpoint_handoff_ready
        from staged_s05_overlap import admission as shared_admission, historical_cylinder_training_ready

        if lean_soft_bc == 'qualify':
            command = [str(RUNNER), '-B', str(ROOT/'scripts/qualify_s19_s12_transfer_replay.py'), '--heldout-batch',
                       str(SOFT_BC_BATCH), '--case-count', '1', '--output', str(SOFT_BC_QUALIFICATION)]
        elif lean_soft_bc == 'finish':
            command = [str(RUNNER), '-B', str(ROOT/'scripts/qualify_s19_s12_transfer_replay.py'),
                       '--finish-qualified-panel', str(SOFT_BC_QUALIFICATION)]
        elif lean_soft_bc == 'guided-end':
            command = [str(RUNNER), '-B', str(ROOT/'scripts/qualify_s19_s12_transfer_replay.py'),
                       '--transfer-qualified-checkpoint', str(SOFT_BC_QUALIFICATION), str(GUIDED_END_QUALIFICATION)]
        elif lean_soft_bc == 'native-end':
            command = [str(RUNNER), '-B', str(ROOT/'scripts/qualify_s19_s12_transfer_replay.py'),
                       '--native-confirmation', str(SOFT_GUIDED_END_BATCH), '--output', str(SOFT_GUIDED_END_PARITY)]
        elif lean_soft_bc == 'stiff-ppo':
            command = [str(RUNNER), '-B', __file__, '--stiff-ppo-step']
        elif lean_soft_bc in ('stiff-bc-preview', 'stiff-guided-end-preview'):
            policy, preview = ((SOFT_BC_QUALIFICATION, STIFF_BC_PREVIEW) if lean_soft_bc == 'stiff-bc-preview'
                               else (GUIDED_END_QUALIFICATION, STIFF_GUIDED_END_PREVIEW))
            command = [str(RUNNER), '-B', str(ROOT/'scripts/qualify_s19_s12_transfer_replay.py'),
                       '--absolute-policy-preview', str(STIFF_PPO_PARITY), str(policy), '--output', str(preview)]
        elif lean_soft_bc in ('stiff-bc-confirm', 'stiff-guided-end-confirm'):
            preview = STIFF_BC_PREVIEW if lean_soft_bc == 'stiff-bc-confirm' else STIFF_GUIDED_END_PREVIEW
            command = [str(RUNNER), '-B', str(ROOT/'scripts/qualify_s19_s12_transfer_replay.py'),
                       '--finish-absolute-policy-preview', str(preview)]
        elif lean_soft_bc in ('stiff-residual-stage', 'stiff-residual-confirm'):
            work = stiff_residual_work()
            if work is None or work[0] != cap:
                return EX_TEMPFAIL
            command = [str(RUNNER), '-B', str(ROOT/'scripts/qualify_s19_s12_transfer_replay.py'), *work[3]]
        elif lean_soft_bc in ('fine-preview', 'fine-confirm', 'fine-scene-compact', 'fine-preview-compact'):
            work = fine_transfer_work()
            if work is None:
                return EX_TEMPFAIL
            if lean_soft_bc == 'fine-scene-compact':
                if work[3][0] != '--heldout-batch':
                    return EX_TEMPFAIL
            elif lean_soft_bc == 'fine-preview-compact':
                if work[3][0] not in ('--absolute-policy-preview', '--residual-policy-preview'):
                    return EX_TEMPFAIL
            elif work[0] != cap:
                return EX_TEMPFAIL
            command = [str(RUNNER), '-B', str(ROOT/'scripts/qualify_s19_s12_transfer_replay.py'), *work[3]]
        else:
            command.append('--first-transfer')
    while True:
        if first_transfer or lean_soft_bc is not None:
            if checkpoint_handoff_ready():
                print('S12 releasing a committed replay slot for S13', flush=True)
                return EX_TEMPFAIL
            if first_transfer:
                residual_work = stiff_residual_work()
                needs_native_check = residual_work is not None and residual_work[0] == NATIVE_SPOT_CAP
                if not needs_native_check and historical_cylinder_training_ready(after_exit=(UNIT,)):
                    print('S12 releasing the next replay allocation for the admitted historical S06 training', flush=True)
                    return EX_TEMPFAIL
            ready, status = transfer_admission(cap, shared_admission)
            print('S12 transfer admission:', status, flush=True)
            if not ready:
                return EX_TEMPFAIL
        else:
            wait_for_replay_memory(ADMISSION_DIRECTORY, UNIT, (*S03_COOPERATIVE_CAPS, *S02_CAPS),
                                   lambda waiting: admission(group, waiting), 'S12 batch admission')
        code = monitored_batch(command, group, cap)
        if code != RECHECK_MEMORY:
            return code


def monitored_batch(command, group, cap):
    process = Popen(command, cwd=ROOT, start_new_session=True)
    peak = 0
    pressure_since = None
    try:
        while process.poll() is None:
            used = int((group/'memory.current').read_text())
            peak = max(peak, used)
            available, pressure = memory()
            pressure_since, must_yield = replay_pressure(
                available, pressure, used, pressure_since, monotonic(), reserve_kib=DESKTOP,
                headroom_kib=PRESSURE_HEADROOM, cap_bytes=cap, low_headroom_pressure=PRESSURE)
            if must_yield:
                print(f'S12 batch yielded at {available} KiB, pressure {pressure}, cgroup usage {used} bytes',
                      flush=True)
                return EX_TEMPFAIL
            sleep(.25)
        return process.returncode
    finally:
        if process.poll() is None:
            killpg(process.pid, SIGTERM)
            try:
                process.wait(timeout=3)
            except TimeoutExpired:
                killpg(process.pid, SIGKILL)
                process.wait()
        print(f'S12 batch observed peak {peak/1024**2:.1f} MiB', flush=True)
        print((group/'memory.events').read_text(), flush=True)


def stiff_ppo_step():
    from qualify_s19_s12_transfer_replay import finish_qualified_panel, qualify_heldout_batch
    from run_s19_s12 import PANEL_BATCH, read, write

    if (STIFF_PPO_PANEL/'summary.json').is_file():
        return 0
    if STIFF_PPO_PARITY.is_file():
        start = int(STIFF_PPO_FIRST_BATCH.name.removeprefix('seed_'))
        if read(STIFF_PPO_PARITY)['seeds'] != list(range(start, start+PANEL_BATCH)):
            raise ValueError('Resume requires exact comparison of the entire first S12 batch')
        finish_qualified_panel(STIFF_PPO_PARITY)
        return 0
    proof = qualify_heldout_batch(STIFF_PPO_FIRST_BATCH)
    write(STIFF_PPO_PARITY, proof)
    print(f"Exact S12 {proof['condition']} / {proof['method']} group {proof['seeds']}", flush=True)
    return RECHECK_MEMORY


def stiff_bc_preview_ready(preview=None):
    directory = STIFF_BC_PREVIEW if preview is None else preview
    return all((directory/f'seed_{seed}'/'summary.json').is_file() for seed in (263000, 263008))


def stiff_residual_preview(label):
    return STIFF_PPO_PARITY.parent/f'stiff20kpa_{label}_end_combination_preview'


def stiff_residual_work():
    """Return the next low-memory stage for the two trained stiffness-transfer arms."""
    heldout = STIFF_PPO_PANEL.parents[2]
    for arm in ('residual', 'recovery_R1'):
        label = f'{arm}_s25211'
        step = STIFF_PPO_PANEL.name
        if (heldout/'stiff20kpa'/label/step/'summary.json').is_file():
            continue
        directory = STIFF_PPO_PARITY.parent
        receipt = directory/f'lean_soft5kpa_{label}_end_cpu_parity.json'
        preview = stiff_residual_preview(label)
        if stiff_bc_preview_ready(preview):
            return (NATIVE_SPOT_CAP, f'native_stiff20kpa_{label}_preview_20261203.log',
                    '--confirm-stiff-residual-stage', ('--finish-policy-preview', str(preview)))
        if receipt.is_file():
            action = ('--residual-policy-preview', str(STIFF_PPO_PARITY), str(receipt), '--output', str(preview))
        else:
            source = heldout/'soft5kpa'/label/step/'batches/seed_262000'
            action = ('--heldout-batch', str(source), '--case-count', '1', '--output', str(receipt))
        return LEAN_TRANSFER_CAP, f'lean_stiff20kpa_{label}_20261203.log', '--run-stiff-residual-stage', action
    return None


def stiff_residual_handoff_ready(*, after_exit=()):
    from s19_replay_memory import replay_waiter
    sys.path.insert(0, str(Path(__file__).with_name('runtime')))
    from s13_e1_bounded import checkpoint_handoff_ready
    from staged_s05_overlap import admission as shared_admission, mount_training_ready, populated, s12_checkpoint_handoff_ready

    if (not populated(STIFF_RESIDUAL_QUEUE) or populated(UNIT) or not STIFF_PPO_PARITY.is_file()
            or checkpoint_handoff_ready() or s12_checkpoint_handoff_ready() or mount_training_ready()
            or replay_waiter(ADMISSION_DIRECTORY, S02_REPEAT_UNIT)):
        return False
    work = stiff_residual_work()
    if work is None:
        return False

    def forecast(limit, reserve, peers):
        return shared_admission(limit, reserve, peers, after_exit=after_exit)

    return transfer_admission(work[0], forecast)[0]


def stiff_residual_native_handoff_ready(label, group):
    from staged_s05_overlap import admission as shared_admission, populated

    work = stiff_residual_work()
    if (not populated(STIFF_RESIDUAL_QUEUE) or work is None
            or label not in work[1] or work[0] != LEAN_TRANSFER_CAP):
        return False

    def forecast(limit, reserve, peers):
        return shared_admission(limit, reserve, peers | {UNIT: CAP}, after_exit=(group.name,))

    return transfer_admission(LEAN_TRANSFER_CAP, forecast)[0]


def fine_panels():
    fine = STIFF_PPO_PANEL.parents[2]/'fine'
    directory = STIFF_PPO_PARITY.parent
    for arm, step, receipt in (
            ('guided', 0, SOFT_BC_QUALIFICATION),
            ('guided', 51200, GUIDED_END_QUALIFICATION),
            ('residual', 51200, directory/'lean_soft5kpa_residual_s25211_end_cpu_parity.json'),
            ('recovery_R1', 51200, directory/'lean_soft5kpa_recovery_R1_s25211_end_cpu_parity.json')):
        yield fine/f'{arm}_s25211'/f'step_{step:09d}', arm, receipt


def fine_preview(panel):
    return STIFF_PPO_PARITY.parent/f'fine_{panel.parent.name}_{panel.name}_preview'


def fine_transfer_work():
    directory = STIFF_PPO_PARITY.parent
    scene = directory/'lean_fine_ppo_end_cpu_parity.json'
    for panel, arm, policy in fine_panels():
        if (panel/'summary.json').is_file() or not policy.is_file():
            continue
        preview = fine_preview(panel)
        if (preview/'seed_264000/summary.json').is_file():
            args = ('--finish-policy-preview', str(preview))
            return NATIVE_SPOT_CAP, 'native_fine_transfer_20261203.log', '--confirm-fine-preview', args, panel
        if (panel/'batches/seed_264000/evaluation_progress.json').is_file() and not preview.is_dir():
            continue
        if scene.is_file():
            option = '--absolute-policy-preview' if arm == 'guided' else '--residual-policy-preview'
            args = (option, str(scene), str(policy), '--output', str(preview))
        else:
            batch = panel.parents[1]/'ppo_s25211/step_000051200/batches/seed_264000'
            if not (batch/'summary.json').is_file() or (batch/'qualified_runtime.json').exists():
                return None
            args = ('--heldout-batch', str(batch), '--case-count', '1', '--output', str(scene))
        return FINE_RESUME_CAP, 'lean_fine_transfer_20261203.log', '--run-fine-preview', args, panel
    return None


def fine_transfer_handoff_ready(group, panel):
    from staged_s05_overlap import admission as shared_admission, populated

    work = fine_transfer_work()
    if (not populated(FINE_TRANSFER_QUEUE) or work is None or panel != work[4]
            or (group.name != UNIT and populated(UNIT))):
        return False

    def forecast(limit, reserve, peers):
        return shared_admission(limit, reserve, peers | {UNIT: CAP}, after_exit=(group.name,))

    return transfer_admission(work[0], forecast)[0]


def stiff_bc_handoff_ready(*, after_exit=(), terminal=False):
    """Check whether a completed stage can release the upcoming S12 replay slot."""
    sys.path.insert(0, str(Path(__file__).with_name('runtime')))
    from s13_e1_bounded import checkpoint_handoff_ready
    from staged_s05_overlap import admission as shared_admission, mount_training_ready, populated, s12_checkpoint_handoff_ready

    queue, panel, preview, policy = (
        (STIFF_GUIDED_END_QUEUE, STIFF_GUIDED_END_PANEL, STIFF_GUIDED_END_PREVIEW, GUIDED_END_QUALIFICATION)
        if terminal else (STIFF_BC_QUEUE, STIFF_BC_PANEL, STIFF_BC_PREVIEW, SOFT_BC_QUALIFICATION))
    if (not populated(queue) or populated(UNIT) or (panel/'summary.json').is_file()
            or not (STIFF_PPO_PARITY.is_file() and policy.is_file())
            or checkpoint_handoff_ready() or s12_checkpoint_handoff_ready() or mount_training_ready()):
        return False
    staged = stiff_bc_preview_ready(preview)
    if terminal and not staged:
        return False
    cap = NATIVE_SPOT_CAP if staged else LEAN_TRANSFER_CAP

    def forecast(limit, reserve, peers):
        return shared_admission(limit, reserve, peers, after_exit=after_exit)

    return transfer_admission(cap, forecast)[0]


def transfer_queue(mode='native'):
    sys.path.insert(0, str(Path(__file__).with_name('runtime')))
    from s13_e1_bounded import checkpoint_handoff_ready, populated
    from staged_s05_overlap import (admission as shared_admission, historical_cylinder_training_ready,
                                   mount_training_ready, s12_checkpoint_handoff_ready)

    transfer = {
        'native': (TRANSFER_CAP, 'first_transfer_20261203.log', '--first-transfer'),
        'stiff-ppo': (LEAN_TRANSFER_CAP, 'lean_stiff20kpa_ppo_20261203.log', '--lean-stiff-ppo'),
        'stiff-bc-preview': (LEAN_TRANSFER_CAP, 'lean_stiff20kpa_bc_preview_20261203.log', '--lean-stiff-bc-preview'),
        'stiff-guided-end-preview': (LEAN_TRANSFER_CAP, 'lean_stiff20kpa_guided_end_preview_20261203.log',
                                    '--lean-stiff-guided-end-preview'),
    }.get(mode)
    combination = {
        'stiff-bc-preview': (STIFF_BC_PANEL, STIFF_BC_PREVIEW, 'native_stiff20kpa_bc_preview_20261203.log',
                             '--confirm-stiff-bc-preview'),
        'stiff-guided-end-preview': (STIFF_GUIDED_END_PANEL, STIFF_GUIDED_END_PREVIEW,
                                    'native_stiff20kpa_guided_end_preview_20261203.log',
                                    '--confirm-stiff-guided-end-preview'),
    }.get(mode)
    preview_option = transfer[2] if transfer is not None else None
    previous = None
    while True:
        if mode == 'fine':
            if all((panel/'summary.json').is_file() for panel, _, _ in fine_panels()):
                return 0
            fine_work = fine_transfer_work()
            if fine_work is None:
                status = 'waiting for the registered physical condition or policy qualification'
                if status != previous:
                    print('S12 fine transfer:', status, flush=True)
                    previous = status
                sleep(15)
                continue
            transfer = fine_work[:3]
        if mode == 'stiff-residual-pair':
            work = stiff_residual_work()
            if work is None:
                return 0
            transfer = work[:3]
        if mode == 'stiff-ppo' and (STIFF_PPO_PANEL/'summary.json').is_file():
            return 0
        if combination is not None:
            panel, preview, native_log, native_option = combination
            if (panel/'summary.json').is_file():
                return 0
            if stiff_bc_preview_ready(preview):
                transfer = (NATIVE_SPOT_CAP, native_log, native_option)
        cap, log_name, option = transfer
        if populated(UNIT):
            ready, status = False, 'waiting for the current S12 allocation'
        elif checkpoint_handoff_ready():
            ready, status = False, 'keeping the next committed replay slot open for S13'
        elif s12_checkpoint_handoff_ready():
            ready, status = False, 'keeping the next transfer slot available for S05'
        elif mount_training_ready():
            ready, status = False, 'keeping the next transfer slot available for S05 training'
        elif mode == 'native' and historical_cylinder_training_ready():
            ready, status = False, 'keeping the next transfer slot available for historical S06 training'
        else:
            ready, status = transfer_admission(cap, shared_admission)
        if status != previous:
            print('S12 transfer queue:', option, status, flush=True)
            previous = status
        if ready:
            log = ROOT/'artifacts/orca_benchmark_suite/S19/S12'/log_name
            command = ['systemd-run', '--user', '--wait', '--collect', '--quiet',
                       f'--unit={UNIT.removesuffix(".service")}', f'--working-directory={ROOT}',
                       f'--property=MemoryMax={cap//1024**2}M', f'--property=MemoryHigh={cap//1024**2-48}M',
                       '--property=MemorySwapMax=0', '--property=Nice=8',
                       f'--property=StandardOutput=append:{log}', f'--property=StandardError=append:{log}',
                       '--', sys.executable, '-B', __file__, option]
            code = run(command, cwd=ROOT, check=False).returncode
            if mode == 'fine' and code == 0:
                if fine_transfer_work() == fine_work:
                    raise RuntimeError('The qualified fine transfer did not commit its output')
                continue
            if mode == 'stiff-residual-pair' and code == 0:
                if stiff_residual_work() == work:
                    raise RuntimeError('The S12 residual stage ended before saving its output')
                continue
            if combination is not None and option == preview_option and code == 0:
                if not stiff_bc_preview_ready(preview):
                    raise RuntimeError('The S12 preview ended before both batches were saved')
                continue
            if code != EX_TEMPFAIL and not populated(UNIT):
                return code
        sleep(15)


if __name__ == '__main__':
    arguments = sys.argv[1:]
    if arguments == ['--first-transfer-queue']:
        raise SystemExit(transfer_queue())
    if arguments == ['--stiff-ppo-queue']:
        raise SystemExit(transfer_queue('stiff-ppo'))
    if arguments == ['--stiff-bc-preview-queue']:
        raise SystemExit(transfer_queue('stiff-bc-preview'))
    if arguments == ['--stiff-guided-end-preview-queue']:
        raise SystemExit(transfer_queue('stiff-guided-end-preview'))
    if arguments == ['--stiff-residual-pair-queue']:
        raise SystemExit(transfer_queue('stiff-residual-pair'))
    if arguments == ['--fine-transfer-queue']:
        raise SystemExit(transfer_queue('fine'))
    if arguments == ['--run-fine-preview']:
        raise SystemExit(guard(False, lean_soft_bc='fine-preview'))
    if arguments == ['--confirm-fine-preview']:
        raise SystemExit(guard(False, lean_soft_bc='fine-confirm'))
    if arguments == ['--qualify-fine-scene-compact']:
        raise SystemExit(guard(False, lean_soft_bc='fine-scene-compact'))
    if arguments == ['--run-fine-preview-compact']:
        raise SystemExit(guard(False, lean_soft_bc='fine-preview-compact'))
    if arguments == ['--run-stiff-residual-stage']:
        raise SystemExit(guard(False, lean_soft_bc='stiff-residual-stage'))
    if arguments == ['--confirm-stiff-residual-stage']:
        raise SystemExit(guard(False, lean_soft_bc='stiff-residual-confirm'))
    if arguments == ['--lean-stiff-ppo']:
        raise SystemExit(guard(False, lean_soft_bc='stiff-ppo'))
    if arguments == ['--lean-stiff-bc-preview']:
        raise SystemExit(guard(False, lean_soft_bc='stiff-bc-preview'))
    if arguments == ['--confirm-stiff-bc-preview']:
        raise SystemExit(guard(False, lean_soft_bc='stiff-bc-confirm'))
    if arguments == ['--lean-stiff-guided-end-preview']:
        raise SystemExit(guard(False, lean_soft_bc='stiff-guided-end-preview'))
    if arguments == ['--confirm-stiff-guided-end-preview']:
        raise SystemExit(guard(False, lean_soft_bc='stiff-guided-end-confirm'))
    if arguments == ['--stiff-ppo-step']:
        raise SystemExit(stiff_ppo_step())
    if arguments == ['--qualify-soft-bc']:
        raise SystemExit(guard(False, lean_soft_bc='qualify'))
    if arguments == ['--finish-soft-bc']:
        raise SystemExit(guard(False, lean_soft_bc='finish'))
    if arguments == ['--finish-soft-guided-end']:
        raise SystemExit(guard(False, lean_soft_bc='guided-end'))
    if arguments == ['--confirm-soft-guided-end']:
        raise SystemExit(guard(False, lean_soft_bc='native-end'))
    if (set(arguments)-{'--batch', '--first-nominal', '--first-transfer'}
            or {'--first-nominal', '--first-transfer'} <= set(arguments)):
        raise ValueError(f'Unrecognized S12 options: {arguments}')
    if '--batch' in arguments:
        raise SystemExit(replay('--first-nominal' in arguments, '--first-transfer' in arguments))
    else:
        raise SystemExit(guard('--first-nominal' in arguments, '--first-transfer' in arguments))
