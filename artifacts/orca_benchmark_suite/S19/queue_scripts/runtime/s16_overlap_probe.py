"""Qualify and resume one frozen S16 panel during supervised S15 training."""
from argparse import ArgumentParser
from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock
from os import EX_TEMPFAIL, EX_UNAVAILABLE, killpg
from pathlib import Path
from runpy import run_path
from signal import SIGKILL, SIGTERM
from subprocess import Popen, TimeoutExpired, run
from time import monotonic, sleep

import schedule
from s15_first_repeat import gate_waiters
from s19_replay_memory import replay_pressure
from staged_s05_overlap import admission, historical_cylinder_training_ready


S15 = 'dexmv-s19-s15-early-repeat.service'
STOP_FLOOR = 2304*1024
PANEL_BASE = schedule.OUTPUT/'S15/S16_repeats/open_holdout'
EXTRA_PEERS = {S15: 2304*1024**2}
CROSS_PHASE_REPLAYS = ('cross-phase', 'ppo-cross-phase', 'historical-cross-phase', 'recovery-cross-phase')
PPO_QUEUE_UNIT = 's19-s16-ppo-qualification-queue.service'
PPO_QUALIFICATION_PANEL = PANEL_BASE/'ppo/open/p1/nominal/step_000010240/episodes.json'


def supervisor_running():
    group = schedule.PARENT_GROUP.with_name(S15)
    try:
        return 'populated 1' in (group/'cgroup.events').read_text().splitlines()
    except FileNotFoundError:
        return False


def ppo_qualification_ready():
    group = schedule.PARENT_GROUP.with_name(PPO_QUEUE_UNIT)
    try:
        populated = 'populated 1' in (group/'cgroup.events').read_text().splitlines()
    except FileNotFoundError:
        return False
    if not populated or PPO_QUALIFICATION_PANEL.is_file():
        return False
    return admission(704, STOP_FLOOR, {S15: 1536*1024**2})[0]


def guarded_replay(replay, limit, require_s15, panel=None, handoff_gate=None):
    runner = schedule.OUTPUT.parent/'S17/F01_registered/reproduction/python_cpu'
    panel_scripts = {'followup': 's16_followup.py', 'nominal': 's16_compact_panel.py',
                     'cross-phase': 's16_compact_cross_phase.py',
                     'ppo-cross-phase': 's16_compact_ppo.py', 'historical-cross-phase': 's16_compact_ppo.py',
                     'recovery-cross-phase': 's16_compact_cross_phase.py'}
    if replay in panel_scripts:
        script = PANEL_BASE/'reproduction'/panel_scripts[replay]
    else:
        script = Path(__file__).with_name('s16_compact_probe.py')
    command = [str(runner), '-B', script, str(PANEL_BASE)]
    if replay == 'stream':
        command.append('--stream')
    elif replay == 'compact':
        command.append('--batched')
    elif replay == 'nominal':
        command.extend(('--condition', 'nominal', '--step', '20480'))
    elif replay in CROSS_PHASE_REPLAYS:
        series, phase, condition, step = panel
        command.extend(('--series', series, '--phase', str(phase),
                        '--condition', condition, '--step', str(step)))
        if replay in ('historical-cross-phase', 'recovery-cross-phase'):
            command.extend(('--arm', replay.removesuffix('-cross-phase')))
    worker = Popen(command,
                   cwd=schedule.ROOT, start_new_session=True)
    group = schedule.PARENT_GROUP
    pressure_since = None
    try:
        while worker.poll() is None:
            available, pressure, nonfile, current, clean = schedule.sample()
            pressure_since, must_yield = replay_pressure(
                available, pressure, max(nonfile, current-clean), pressure_since, monotonic(),
                reserve_kib=STOP_FLOOR, headroom_kib=512*1024, cap_bytes=limit*1024**2,
                low_headroom_pressure=.12)
            if must_yield:
                print(f'S16 yielding with {available=} {pressure=} {nonfile=} {current=}', flush=True)
                return EX_TEMPFAIL
            if require_s15 and not supervisor_running():
                if handoff_gate is None:
                    print('S15 ended; resume S16 in the ordinary replay queue', flush=True)
                    return EX_UNAVAILABLE
                try:
                    flock(handoff_gate, LOCK_EX | LOCK_NB)
                except BlockingIOError:
                    if not gate_waiters(Path(handoff_gate.name), (S15,), ())[0]:
                        print('S16 yielding during the released memory reservation handoff', flush=True)
                        return EX_TEMPFAIL
                else:
                    # The caller keeps this handle open until the evaluator exits.
                    require_s15 = False
                    print('S16 continued under its own memory reservation after S15 ended', flush=True)
            sleep(.2)
        if worker.returncode == 0 and replay in panel_scripts:
            reporter = schedule.ROOT/'scripts/report_s19_s16_curriculum_progress.py'
            code = run([runner, '-B', reporter], cwd=schedule.ROOT, check=False).returncode
            if code == 0 and replay in CROSS_PHASE_REPLAYS:
                plotter = schedule.ROOT/'scripts/plot_s19_s16_curves.py'
                plot = run([runner, '-B', plotter, PANEL_BASE/'verified_progress.json',
                            PANEL_BASE/'S16_matched_single_push_curves.pdf'],
                           cwd=schedule.ROOT, check=False)
                if plot.returncode:
                    print('S16 curve PDF refresh failed; the panel scores are verified', flush=True)
            return code
        return worker.returncode
    finally:
        if worker.poll() is None:
            killpg(worker.pid, SIGTERM)
            try:
                worker.wait(timeout=3)
            except TimeoutExpired:
                killpg(worker.pid, SIGKILL)
                worker.wait()
        for name in ('memory.peak', 'memory.swap.current', 'memory.events'):
            print(name, (group/name).read_text().strip(), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--projected-desktop-mib', type=int, choices=(1472, 1600, 2048, 2176, 2304), default=1600)
    parser.add_argument('--replay', choices=('compact', 'stream', 'followup', 'nominal', *CROSS_PHASE_REPLAYS),
                        default='stream')
    parser.add_argument('--condition', choices=('nominal', 'push960'), default='push960')
    parser.add_argument('--series', choices=('open', 'curriculum', 'approach-wide'), default='open')
    parser.add_argument('--phase', type=int, choices=(1, 2, 3), default=2)
    parser.add_argument('--step', type=int, choices=(0, 10240, 20480), default=10240)
    parser.add_argument('--memory-mib', type=int, choices=(640, 672, 704, 832), default=832)
    parser.add_argument('--shared-admission', action='store_true',
                        help='Use the common gate while the separate S15 supervisor is absent')
    options = parser.parse_args()
    cross_phase = options.replay in CROSS_PHASE_REPLAYS
    if options.phase == 1 and options.replay not in ('ppo-cross-phase', 'historical-cross-phase'):
        parser.error('Phase 1 is available for the two PPO cross-phase evaluators')
    if options.step == 0 and options.replay not in ('ppo-cross-phase', 'historical-cross-phase', 'recovery-cross-phase'):
        parser.error('Step zero is available for a missing registered boundary replay')
    if options.memory_mib < 832 and options.replay == 'stream':
        parser.error('The smaller bound is for the measured compact batch')
    minimum = {'cross-phase': 640, 'ppo-cross-phase': 672, 'historical-cross-phase': 672}.get(options.replay, 704)
    if options.memory_mib < minimum:
        parser.error('Use the reduced allocation only for a measured cross-phase replay')
    panel = (options.series, options.phase, options.condition, options.step)
    group = schedule.PARENT_GROUP
    if (int((group/'memory.max').read_text()) != options.memory_mib*1024**2
            or (group/'memory.swap.max').read_text().strip() != '0'):
        raise ValueError('Require the agreed low-memory S16 allocation')
    if options.replay == 'cross-phase' and options.phase == 3 and ppo_qualification_ready():
        print('S16 releasing the next allocation for the admitted PPO qualification', flush=True)
        return EX_TEMPFAIL
    if cross_phase and options.shared_admission:
        soft = run_path(str(Path(__file__).resolve().parents[1]/'s12-nominal-holdout.py'))
        if soft['stiff_bc_handoff_ready'](after_exit=(group.name,), terminal=True):
            print('Giving the ready S12 terminal native check the slot between S16 panels', flush=True)
            return EX_TEMPFAIL
        if soft['stiff_residual_handoff_ready'](after_exit=(group.name,)):
            print('Giving the ready S12 stiffness-transfer residual replay the slot between S16 panels', flush=True)
            return EX_TEMPFAIL
        fine_work = soft['fine_transfer_work']()
        if fine_work is not None and soft['fine_transfer_handoff_ready'](group, fine_work[4]):
            print('Giving the ready S12 fine-timestep replay the slot between S16 panels', flush=True)
            return EX_TEMPFAIL
        if historical_cylinder_training_ready(after_exit=(group.name,)):
            print('Giving admitted historical S06 training the slot between S16 panels', flush=True)
            return EX_TEMPFAIL
    gate = schedule.REPLAY_ADMISSION_DIRECTORY/'admission.lock'
    with gate.with_name('s16_overlap.lock').open('a') as single, gate.open('a') as shared:
        try:
            flock(single, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            return EX_TEMPFAIL
        deadline = monotonic()+120
        consecutive = 0
        while (options.shared_admission or supervisor_running()) and monotonic() < deadline:
            peers = ({S15: 1536*1024**2} if cross_phase else EXTRA_PEERS)
            ready, status = admission(options.memory_mib, options.projected_desktop_mib*1024, peers)
            print(status, flush=True)
            consecutive = consecutive+1 if ready else 0
            if consecutive == 3:
                try:
                    flock(shared, LOCK_EX | LOCK_NB)
                except BlockingIOError:
                    if cross_phase:
                        owned, _ = gate_waiters(gate, (S15,), ())
                        if owned and supervisor_running():
                            print('S16 admitted alongside the active S15 reservation', status, flush=True)
                            return guarded_replay(options.replay, options.memory_mib,
                                                  require_s15=True, panel=panel, handoff_gate=shared)
                    elif not options.shared_admission:
                        return guarded_replay(options.replay, options.memory_mib, require_s15=True)
                else:
                    if not options.shared_admission:
                        return EX_TEMPFAIL
                    ready, status = admission(options.memory_mib, options.projected_desktop_mib*1024, peers)
                    if ready:
                        print('S16 admitted by the common gate', status, flush=True)
                        return guarded_replay(options.replay, options.memory_mib,
                                              require_s15=False, panel=panel)
                    flock(shared, LOCK_UN)
                consecutive = 0
            sleep(3)
    return EX_TEMPFAIL if options.shared_admission or supervisor_running() else EX_UNAVAILABLE


if __name__ == '__main__':
    raise SystemExit(main())
