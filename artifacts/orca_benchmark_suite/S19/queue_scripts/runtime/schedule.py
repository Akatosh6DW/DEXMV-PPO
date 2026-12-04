"""Run bounded native physics jobs in an idle memory window."""
import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from json import loads
from os import EX_TEMPFAIL, getenv, killpg
from pathlib import Path
from signal import SIGKILL, SIGTERM
import subprocess
from time import monotonic, sleep

from run_s19_serial_queue import ROOT, OUTPUT, REPLAY_ADMISSION_DIRECTORY, S03_VERIFIED_ISOLATED_UNIT, S03_OVERLAP_PEER_CAPS
from s19_replay_memory import replay_waiter


PARENT_GROUP = Path('/sys/fs/cgroup')/next(
    row[3:].lstrip('/') for row in Path('/proc/self/cgroup').read_text().splitlines()
    if row.startswith('0::'))
DESKTOP_KIB = 2048*1024
PROBE_START_KIB = DESKTOP_KIB + 1280*1024
PROBE_STOP_BYTES = 1360*1024**2
UNITS = (S03_VERIFIED_ISOLATED_UNIT, *S03_OVERLAP_PEER_CAPS, 'dexmv-s19-s03-controls-isolated.service',
         'dexmv-s19-shape-transfer-pilots.service')


def host_memory():
    available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                     if line.startswith('MemAvailable:'))
    pressure = next(float(line.split()[1].split('=')[1]) for line in Path('/proc/pressure/memory').read_text().splitlines()
                    if line.startswith('full '))
    return available, pressure


def ready(minimum):
    available, pressure = host_memory()
    if available < minimum or pressure >= .12:
        return False
    for unit in UNITS:
        if unit == PARENT_GROUP.name:
            continue
        events = PARENT_GROUP.with_name(unit)/'cgroup.events'
        try:
            populated = 'populated 1' in events.read_text().splitlines()
        except FileNotFoundError:
            populated = False
        if populated and not replay_waiter(REPLAY_ADMISSION_DIRECTORY, unit):
            return False
    return True


def sample():
    available, pressure = host_memory()
    stats = dict(row.split() for row in (PARENT_GROUP/'memory.stat').read_text().splitlines())
    nonfile = sum(int(stats[key]) for key in ('anon', 'shmem', 'kernel'))
    current = int((PARENT_GROUP/'memory.current').read_text())
    return available, pressure, nonfile, current, clean_inactive_file(stats)


def clean_inactive_file(stats):
    # Keep file pages that may still be mapped, dirty, or being written back.
    clean = int(stats['file']) - sum(int(stats[key]) for key in
        ('shmem', 'file_dirty', 'file_writeback', 'file_mapped'))
    return min(int(stats['inactive_file']), max(0, clean))


def split_label_production_ready(history):
    path = history/'split_label_production_20261128.json'
    if not path.is_file():
        return False
    receipt = loads(path.read_bytes())
    collector = ROOT/'scripts'/'s19_cube_retarget.py'
    return (receipt['comparison'] == 'exact' and len(receipt['compared']) == 24
            and receipt['executed_collector_sha256'] == sha256(collector.read_bytes()).hexdigest())


def run(arm, output, mapping=None, *, desktop_kib=DESKTOP_KIB, bound_mib=1472,
        bounded_soft_trial=False, split_pad_compilation=False, guard_s06=False):
    transitions = ('s12-transition-qualification', 's12-ppo-transition-qualification')
    if bounded_soft_trial and arm not in (*transitions, 's12-lean-resume', 's12-four-method-report'):
        raise ValueError('The smaller process bound is qualified only for S12 replay')
    runner = OUTPUT.parent/'S17/F01_registered/reproduction/python_cpu'
    probe = Path(__file__).with_name('probe.py')
    if arm in ('pause-after-mode', 'resume'):
        probe = probe.with_name('resume_probe.py')
    command = [str(runner), '-B', str(probe), arm, str(output)]
    if arm in ('lazy-torch-pair','s03-checkpoint-network-only'):
        command = [str(runner), '-B', str(probe.with_name('ordinary_probe.py')),str(output)]
        if arm == 's03-checkpoint-network-only':
            command.append('--checkpoint-network-only')

    if arm == 's12-lazy-torch':
        command = [str(runner), '-B', str(probe.with_name('soft_probe.py')),str(output)]
    if arm == 's05-t01-labels':
        command = [str(runner), '-B', str(probe.with_name('pad_labels.py')),str(output)]
        if mapping:
            command.append('--labels-only')
            if split_label_production_ready(output):
                command.append('--split-compilation')
    if arm in ('pad-single-reset', 'pad-split-label'):
        command = [str(runner), '-B', str(probe.with_name('pad_batch_probe.py')), str(output)]
        if arm == 'pad-split-label':
            command.append('--production')
    if arm == 'pad-split-fit':
        command = [str(runner), '-B', str(probe.with_name('pad_split_fit.py')), str(output)]
    if arm == 'pad-zero-ppo':
        command = [str(runner), '-B', str(probe.with_name('pad_zero_checkpoints.py')), str(output)]
    if arm == 's03-final-yaw':
        command = [str(runner), '-B', str(ROOT/'scripts'/'replay_s19_s03_checkpoint.py'),
                   '--run', str(output/'recovery_R1'), '--output', str(output/'s03_recovery_transfer'),
                   '--budget', '655360', '--condition', 'B2_yaw', '--preview-first-block',
                   '--reuse-compilation', 'B2_yaw', '--reuse-audit-loads', 'B2_yaw']
    if arm == 's03-reference-adjusted':
        command = [str(runner), '-B', str(ROOT/'scripts'/'report_s19_s03_reference_adjusted.py')]
    if arm in ('s16-compact', 's16-stream'):
        command = [str(runner), '-B', str(probe.with_name('s16_compact_probe.py')), str(output)]
        if arm == 's16-stream':
            command.append('--stream')
    if arm == 's17-zero-reference':
        command = [str(runner), '-B', str(probe.with_name('s17_zero_reference.py')), str(output)]
    if arm == 's12-native-trace':
        command = [str(runner), '-B', str(probe.with_name('s12_native_trace.py')), str(output)]
    if arm == 's12-actor-parity':
        command = [str(runner), '-B', str(probe.with_name('s12_actor_parity.py')), str(output)]
    if arm == 's12-lean-loop':
        command = [str(runner), '-B', str(probe.with_name('s12_lean_closed_loop.py')), str(output)]
    if arm == 's12-lean-resume':
        command = [str(runner), '-B', str(probe.with_name('s12_lean_resume.py')), str(output)]
        if mapping:
            command.extend(('--method', mapping[0]))
    if arm in transitions:
        command = [str(runner), '-B', str(probe.with_name('s12_transition_qualification.py')), str(output)]
        if arm == 's12-ppo-transition-qualification':
            command.extend(('--method', 'ppo'))
        if mapping:
            command.append('--interrupt')
    if arm == 's12-ppo-qualification':
        command = [str(runner), '-B', str(probe.with_name('s12_ppo_qualification.py')), str(output)]
    if arm == 's12-four-method-report':
        command = [str(runner), '-B', str(ROOT/'scripts/report_s19_s12_nominal_prefix.py'), str(output),
                   '--seed', '25211', '--controls', 'residual', 'guided', 'ppo', '--include-committed-groups']
    if arm == 'pad-history-labels':
        key, labels_only = mapping
        command = [str(runner), '-B', str(probe.with_name('pad_followup.py')), str(output), '--key', key]
        if labels_only:
            command.append('--labels-only')
        if split_pad_compilation or desktop_kib < DESKTOP_KIB:
            command.append('--staged-s05')
        if guard_s06:
            command.append('--guard-s06')
    if arm == 's06-t02-training':
        command = [str(runner), '-B', str(ROOT/'scripts/run_s19_pad_history.py'), '--task', 'S06',
                   '--only', 'T02_residual_probe_retry', '--minimum-memory-kib', str(desktop_kib)]
    if arm in ('s16-residual-open', 's16-resume-open'):
        name = 'replay_s19_s16_holdout.py' if arm == 's16-resume-open' else 'evaluate_s19_s16_curriculum.py'
        command = [str(runner), '-B', str(ROOT/'scripts'/name),
                   '--arm','residual','--series','open','--stage','1','--steps','10240',
                   '--conditions','push960','--workers','1']
    process = subprocess.Popen(command, cwd=ROOT, start_new_session=True)
    bounded_label_trial = desktop_kib < DESKTOP_KIB
    limit_seconds = 900 if arm in ('s16-resume-open', 's05-t01-labels', 'pad-history-labels', 's06-t02-training') else 160
    deadline = monotonic()+(240 if bounded_label_trial else limit_seconds)
    current_limit = min(int((PARENT_GROUP/'memory.max').read_text()), bound_mib*1024**2)-40*1024**2
    pressure_limit = .10 if desktop_kib < 1856*1024 else .25 if bounded_label_trial else .50
    soft_cpu = ('s12-lean-loop', 's12-lean-resume', *transitions, 's12-ppo-qualification')
    nonfile_limit = 360*1024**2 if arm in soft_cpu else PROBE_STOP_BYTES
    if bounded_soft_trial:
        deadline = monotonic()+90
        pressure_limit = .05
        nonfile_limit = 220*1024**2
    peak = 0
    try:
        while process.poll() is None:
            available, pressure, nonfile, current, reclaimable = sample()
            peak = max(peak,nonfile)
            used_for_limit = nonfile if arm == 's03-reference-adjusted' else current
            if arm in ('pad-history-labels', 's06-t02-training'):
                used_for_limit = max(nonfile, current-reclaimable)
            if (available < desktop_kib or pressure >= pressure_limit
                    or nonfile >= nonfile_limit or used_for_limit >= current_limit or monotonic()>deadline):
                print(f'Probe yielded: host_available_kib={available} full_pressure={pressure} '
                      f'nonfile_bytes={nonfile} current_bytes={current} guarded_bytes={used_for_limit}', flush=True)
                return EX_TEMPFAIL
            sleep(.2)
        return process.returncode
    finally:
        if process.poll() is None:
            killpg(process.pid, SIGTERM)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                killpg(process.pid, SIGKILL)
                process.wait()
        print(f'Probe peak non-file bytes: {peak}',flush=True)
        for name in ('memory.events','memory.peak','memory.swap.current'):
            print(name,(PARENT_GROUP/name).read_text().strip(),flush=True)


def pad_history_jobs(output, desktop_kib):
    bindings = loads((output/'pad_history_mapping_reuse_20261128.json').read_bytes())
    staged = desktop_kib < DESKTOP_KIB
    jobs = []
    for task, group in bindings.items():
        if staged and task != 'S05':
            continue
        for key, entry in group['bindings'].items():
            root = OUTPUT/task/'development_history'/'mapping'/key
            if entry['fit_ready'] or (root/'verified_historical_mapping.json').is_file():
                continue
            if 'T01_residual_probe' in entry['recipes'] and not (output/'T01_mapping_verified.json').is_file():
                continue
            if (root/'fit'/'fit.json').is_file():
                jobs.append((key, False, desktop_kib+128*1024))
            elif all((root/split/'complete.json').is_file() for split in ('train', 'valid')):
                jobs.append((key, False, desktop_kib+(550 if staged else 1088)*1024))
            else:
                jobs.append((key, True, desktop_kib+(650 if staged else 720)*1024))
    return jobs


def t01_store(output):
    bindings = loads((output/'pad_history_mapping_reuse_20261128.json').read_bytes())['S05']['bindings']
    key = next(key for key, entry in bindings.items() if 'T01_residual_probe' in entry['recipes'])
    return output/'mapping'/key


def has_label_banks(root):
    return all((root/split/'complete.json').is_file() for split in ('train', 'valid'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm', choices=('original','recovery_R1','original-pair','resume-cycle','s16-residual-open','s16-resume-open','lazy-torch-pair','s12-lazy-torch','s03-checkpoint-network-only','s05-t01-labels','pad-history-labels','pad-single-reset','pad-split-label','pad-split-fit','pad-zero-ppo','s03-final-yaw','s03-reference-adjusted','s16-compact','s16-stream','s17-zero-reference','s12-native-trace','s12-actor-parity','s12-lean-loop'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--wait-sec', type=int, default=300)
    parser.add_argument('--label-desktop-mib', type=int, choices=(1600, 1728, 1856))
    parser.add_argument('--allocator-trial', action='store_true')
    args = parser.parse_args()
    if args.label_desktop_mib is not None and args.arm not in ('s05-t01-labels', 'pad-split-label', 'pad-split-fit',
                                                              'pad-history-labels', 'pad-zero-ppo', 's03-final-yaw',
                                                              's03-reference-adjusted', 's16-compact', 's16-stream',
                                                              's17-zero-reference', 's12-native-trace', 's12-actor-parity',
                                                              's12-lean-loop'):
        parser.error('The calibrated desktop reserve applies only to the bounded native workload')
    if args.label_desktop_mib == 1728 and args.arm not in ('s16-stream', 's17-zero-reference', 's12-native-trace',
                                                         's12-actor-parity', 's12-lean-loop'):
        parser.error('The lower desktop reserve only applies to the timed physical probes')
    if args.label_desktop_mib == 1600 and args.arm != 's12-lean-loop':
        parser.error('The 1600 MiB reserve only applies to the measured S12 closed-loop trial')
    if args.allocator_trial and (args.label_desktop_mib is None or getenv('MALLOC_ARENA_MAX') != '2'):
        parser.error('The allocator trial requires the bounded label window and two allocator arenas')
    if (PARENT_GROUP/'memory.swap.max').read_text().strip() != '0':
        parser.error('Run this probe with zero swap')
    if int((PARENT_GROUP/'memory.max').read_text()) > 1472*1024**2:
        parser.error('Run this probe with a 1472 MiB memory cap or lower')
    gate = REPLAY_ADMISSION_DIRECTORY/'admission.lock'
    deadline = monotonic()+args.wait_sec
    desktop_kib = args.label_desktop_mib*1024 if args.label_desktop_mib is not None else DESKTOP_KIB
    if args.arm == 'pad-history-labels':
        if not has_label_banks(t01_store(args.output)):
            print('The T01 label banks are still being prepared by their dedicated worker', flush=True)
            return EX_TEMPFAIL
        if desktop_kib < DESKTOP_KIB:
            proof = args.output/'split_fit_equivalence_20261128.json'
            fitter = ROOT/'scripts'/'fit_s19_cube_retarget.py'
            if (not split_label_production_ready(args.output) or not proof.is_file()
                    or loads(proof.read_bytes())['fitter_sha256'] != sha256(fitter.read_bytes()).hexdigest()):
                parser.error('Historical S05 staging requires the actual label and fit equivalence receipts')
        jobs = pad_history_jobs(args.output, desktop_kib)
        if not jobs:
            return 0
        print(f'Waiting to prepare one of {len(jobs)} audited historical mappings', flush=True)
        while monotonic()<deadline:
            with gate.open('a') as lock:
                try:
                    flock(lock, LOCK_EX | LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    for key, labels_only, minimum in jobs:
                        if ready(minimum):
                            sleep(2)
                            if ready(minimum):
                                sleep(2)
                                if ready(minimum):
                                    print(f'Reserved {key} labels_only={labels_only} threshold={minimum}', flush=True)
                                    code = run(args.arm, args.output, (key, labels_only), desktop_kib=desktop_kib)
                                    return code or (EX_TEMPFAIL if pad_history_jobs(args.output, desktop_kib) else 0)
            sleep(4)
        return EX_TEMPFAIL
    future = args.output/'residual/open/p1/push960/step_000010240'
    t01_labels_only = False
    t01_forecast = 720
    if args.arm == 's05-t01-labels':
        if (args.output/'T01_mapping_verified.json').is_file():
            return 0
        store = t01_store(args.output)
        t01_labels_only = not has_label_banks(store)
        if t01_labels_only and split_label_production_ready(args.output):
            t01_forecast = 600 if args.allocator_trial else 680
        if not t01_labels_only and not (store/'fit'/'fit.json').is_file():
            t01_forecast = 1088
        if args.label_desktop_mib is not None and not t01_labels_only:
            print('The T01 label banks are complete; the dedicated fitter keeps its original budget', flush=True)
            return 0
    if args.arm == 'pad-split-label' and split_label_production_ready(args.output):
        return 0
    if args.arm == 'pad-split-fit':
        receipt = args.output/'split_fit_equivalence_20261128.json'
        if receipt.is_file() and not has_label_banks(t01_store(args.output)):
            print('The archival fit passed; awaiting the two T01 label banks', flush=True)
            return EX_TEMPFAIL
    if args.arm in ('s16-resume-open', 's16-compact', 's16-stream') and (future/'episodes.json').is_file():
        print('S16 test panel already committed',flush=True)
        return 0
    s16_forecast = 896
    if args.arm == 's16-resume-open':
        checkpoint = future/'replay_progress.json'
        if checkpoint.is_file() and len(loads(checkpoint.read_text())['episodes']) == 48:
            s16_forecast = 864
    minimum = {'s16-resume-open': DESKTOP_KIB+s16_forecast*1024,
               'lazy-torch-pair': DESKTOP_KIB+832*1024, 's12-lazy-torch': DESKTOP_KIB+864*1024,
               's03-checkpoint-network-only': DESKTOP_KIB+768*1024,
               'pad-single-reset': DESKTOP_KIB+600*1024,
               'pad-split-label': desktop_kib+(600 if args.allocator_trial else 680)*1024,
               'pad-split-fit': desktop_kib+650*1024,
               'pad-zero-ppo': desktop_kib+(650 if args.allocator_trial else 740)*1024,
               's03-final-yaw': desktop_kib+720*1024,
               's03-reference-adjusted': desktop_kib+(96 if args.label_desktop_mib is not None else 144)*1024,
               's16-compact': desktop_kib+620*1024,
               's16-stream': desktop_kib+465*1024,
               's17-zero-reference': desktop_kib+110*1024,
               's12-native-trace': desktop_kib+125*1024,
               's12-actor-parity': desktop_kib+210*1024,
               's12-lean-loop': desktop_kib+(285 if args.label_desktop_mib == 1600 else 300)*1024,
               's05-t01-labels': desktop_kib+t01_forecast*1024}.get(args.arm,PROBE_START_KIB)
    print(f'Waiting for one idle verification window with {minimum} KiB available',flush=True)
    while monotonic()<deadline:
        with gate.open('a') as lock:
            try:
                flock(lock,LOCK_EX|LOCK_NB)
            except BlockingIOError:
                pass
            else:
                if ready(minimum):
                    sleep(2)
                    if ready(minimum):
                        sleep(2)
                        if ready(minimum):
                            print('Reserved the idle verification window',flush=True)
                            if args.arm == 'resume-cycle':
                                mode = args.output.parent/'.control_modes'/args.output.name/'nominal_closed.npz'
                                if not mode.exists():
                                    code = run('pause-after-mode',args.output)
                                    if code != EX_TEMPFAIL or not mode.is_file():
                                        return code or 1
                                available,pressure = host_memory()
                                if available < PROBE_START_KIB or pressure >= .12:
                                    return EX_TEMPFAIL
                                return run('resume',args.output)
                            return run(args.arm,args.output,t01_labels_only,desktop_kib=desktop_kib)
        sleep(4)
    print('No idle verification window was available',flush=True)
    return EX_TEMPFAIL


if __name__ == '__main__':
    raise SystemExit(main())
