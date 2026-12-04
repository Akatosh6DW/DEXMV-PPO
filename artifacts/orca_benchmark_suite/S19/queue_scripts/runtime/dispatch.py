"""Share one memory admission process among the existing independent replay jobs."""

from argparse import ArgumentParser
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json
from os import EX_TEMPFAIL, dup, dup2, close
from pathlib import Path
import sys
from time import monotonic, sleep

import schedule


suite = schedule.OUTPUT
history = suite/'S05/development_history'
cube = suite/'cube/s21010'
holdout = suite/'S15/S16_repeats/open_holdout'
soft = suite/'S12/replay_profile_20261128'
soft_today = suite/'S12/replay_profile_20261129'
desktop = schedule.DESKTOP_KIB
calibrated_desktop = 1856*1024
soft_trial_reserve = 1600*1024
soft_cpu_forecast = 190*1024


@dataclass(frozen=True)
class Work:
    arm: str
    output: Path
    log: Path
    reserve: int
    minimum: int
    mapping: tuple | None = None

    @property
    def identity(self):
        return self.arm, self.reserve, self.mapping


def registered_work():
    if schedule.has_label_banks(schedule.t01_store(history)):
        fit_proof = history/'split_fit_equivalence_20261128.json'
        fitter = schedule.ROOT/'scripts/fit_s19_cube_retarget.py'
        staged = (schedule.split_label_production_ready(history) and fit_proof.is_file()
                  and json.loads(fit_proof.read_bytes())['fitter_sha256'] == sha256(fitter.read_bytes()).hexdigest())
        for reserve, log in ((calibrated_desktop, 'remaining_S05_staged_20261128.log'),
                             (desktop, 'remaining_pad_mappings_20261128.log')):
            if reserve == calibrated_desktop and not staged:
                continue
            for key, labels_only, minimum in schedule.pad_history_jobs(history, reserve):
                yield Work('pad-history-labels', history, history/log, reserve, minimum, (key, labels_only))
    if not all((history/name/'zero_checkpoint_comparison.json').is_file()
               for name in ('T01_residual_probe', 'T02_residual_std03')):
        yield Work('pad-zero-ppo', history, history/'T01_T02_zero_ppo_20261128.log',
                   calibrated_desktop, calibrated_desktop+740*1024)
    yaw = cube/'s03_recovery_transfer'
    if not all((yaw/f'B2_yaw_655360_{seed}'/'summary.json').is_file() for seed in range(71000, 71200, 20)):
        yield Work('s03-final-yaw', cube, cube.parent/'S03_final_yaw_calibrated_20261128.log',
                   calibrated_desktop, calibrated_desktop+720*1024)
    if not (holdout/'residual/open/p1/push960/step_000010240/episodes.json').is_file():
        yield Work('s16-compact', holdout, holdout/'S16_compact_resume_20261128.log',
                   calibrated_desktop, calibrated_desktop+620*1024)
        yield Work('s16-resume-open', holdout, holdout.parent/'checkpoint_resume_20261128.log',
                   desktop, desktop+864*1024)
    if not (soft/'lazy_torch_probe.json').is_file():
        yield Work('s12-lazy-torch', soft/'lazy_torch_probe.json', soft/'lazy_torch_probe.log',
                   desktop, desktop+864*1024)
    yield from s12_work()


def s12_work():
    endpoint = suite/'S12/heldout/nominal'
    guided = endpoint/'guided_s25211/step_000051200'
    ppo_panel = endpoint/'ppo_s25211/step_000051200'
    if all((panel/'summary.json').is_file() for panel in (guided, ppo_panel)):
        return

    qualification = soft_today/'lean_closed_loop.json'
    proof = json.loads(qualification.read_bytes()) if qualification.is_file() else None
    if (proof is None or not proof.get('exact') or not proof.get('runtime_sources')
            or any(not Path(path).is_file() or sha256(Path(path).read_bytes()).hexdigest() != value
                   for path, value in proof['runtime_sources'].items())):
        yield Work('s12-lean-loop', qualification, soft_today/'lean_closed_loop_timed.log',
                   soft_trial_reserve, soft_trial_reserve+soft_cpu_forecast)
    else:
        ppo_path = soft_today/'lean_ppo_qualification.json'
        ppo = json.loads(ppo_path.read_bytes()) if ppo_path.is_file() else {}
        if (ppo.get('exact') and ppo.get('method') == 'ppo'
                and ppo.get('runtime_sources') == proof['runtime_sources']
                and not (ppo_panel/'summary.json').is_file()):
            yield Work('s12-lean-resume', soft_today, soft_today/'lean_registered_ppo_resume.log',
                       soft_trial_reserve, soft_trial_reserve+soft_cpu_forecast, ('ppo',))
        if not (guided/'summary.json').is_file():
            yield Work('s12-lean-resume', soft_today, soft_today/'lean_registered_resume.log',
                       soft_trial_reserve, soft_trial_reserve+soft_cpu_forecast)
            transition = soft_today/'lean_transition_qualification.json'
            if not transition.is_file():
                mode = None if transition.with_suffix('.transitions').is_file() else ('interrupt',)
                yield Work('s12-transition-qualification', transition, transition.with_suffix('.log'),
                           soft_trial_reserve, soft_trial_reserve+145*1024, mode)


def bounded_s12_work():
    report = suite/'S12/S12_nominal_s25211_four_method_committed_groups_51200.json'
    common = min(s12_terminal_progress(method) for method in ('guided', 'ppo'))
    previously_reported = len(json.loads(report.read_bytes())['matched_test_seeds']) if report.is_file() else 0
    if common > previously_reported:
        yield Work('s12-four-method-report', report, soft_today/'lean_four_method_report_20261129.log',
                   1472*1024, 1536*1024)

    panels = [work for work in s12_work() if work.arm == 's12-lean-resume']
    if any(work.mapping == ('ppo',) for work in panels):
        qualification = soft_today/'lean_ppo_transition_qualification.json'
        if not qualification.is_file():
            interrupt = None if qualification.with_suffix('.transitions').is_file() else ('interrupt',)
            yield Work('s12-ppo-transition-qualification', qualification, qualification.with_suffix('.log'),
                       1472*1024, 1600*1024, interrupt)
    for work in panels:
        log = work.log.with_name(f'{work.log.stem}_bounded_20261129.log')
        yield replace(work, log=log, reserve=1472*1024, minimum=1600*1024)


def s12_terminal_progress(method):
    batches = suite/'S12/heldout/nominal'/f'{method}_s25211'/'step_000051200/batches'
    cases = 0
    for seed in range(260000, 260064, 8):
        directory = batches/f'seed_{seed}'
        summary = directory/'summary.json'
        if summary.is_file():
            cases += json.loads(summary.read_bytes())['count']
            continue
        journal = directory/'evaluation_progress.json'
        if journal.is_file():
            cases += len(json.loads(journal.read_bytes())['rows'])
        break
    return cases


@contextmanager
def append_log(path):
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [dup(1), dup(2)]
    try:
        with path.open('a') as log:
            for fd in (1, 2):
                dup2(log.fileno(), fd)
            yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for fd, original in enumerate(saved, 1):
            dup2(original, fd)
            close(original)


def record(*words):
    print(datetime.now().isoformat(timespec='seconds'), *words, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--enable', type=Path)
    parser.add_argument('--bounded-s12-panels', action='store_true')
    args = parser.parse_args()
    jobs = bounded_s12_work if args.bounded_s12_panels else registered_work
    if args.plan:
        for work in jobs():
            print(work.arm, work.minimum, work.mapping, work.log.name)
        return
    if args.enable is None:
        parser.error('Set the enable marker used during migration of the waiting processes')
    limit = 384 if args.bounded_s12_panels else 1472
    if ((schedule.PARENT_GROUP/'memory.swap.max').read_text().strip() != '0'
            or int((schedule.PARENT_GROUP/'memory.max').read_text()) > limit*1024**2):
        parser.error('The shared job requires the registered process-group memory limits')
    if args.bounded_s12_panels and not (soft_today/'lean_transition_qualification.json').is_file():
        parser.error('Complete the interrupted S12 replay qualification before using the bounded queue')

    def ready(minimum):
        return schedule.ready(minimum) and (not args.bounded_s12_panels or schedule.host_memory()[1] < .05)

    next_try, failures = {}, set()
    while not args.enable.is_file():
        sleep(2)
    gate = schedule.REPLAY_ADMISSION_DIRECTORY/'admission.lock'
    record('Shared memory admission enabled')
    last_wait = 0
    while True:
        pending = [work for work in jobs() if work.identity not in failures]
        if not pending:
            record('No remaining work in the consolidated queue', 'failed candidates', len(failures))
            return
        available, _ = schedule.host_memory()
        if monotonic()-last_wait >= 60:
            record('Waiting', len(pending), 'candidates', available, 'KiB available')
            last_wait = monotonic()
        eligible = [work for work in pending if work.minimum <= available
                    and next_try.get(work.identity, 0) <= monotonic()]
        eligible.sort(key=lambda work: next_try.get(work.identity, 0))
        if eligible:
            with gate.open('a') as lock:
                try:
                    flock(lock, LOCK_EX | LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    work = eligible[0]
                    if ready(work.minimum):
                        sleep(2)
                        if ready(work.minimum):
                            sleep(2)
                            if ready(work.minimum):
                                record('Starting', work.arm, work.mapping, work.minimum, 'KiB')
                                with append_log(work.log):
                                    record('Shared scheduler', work.arm, work.mapping,
                                           'the process-group memory.peak is cumulative')
                                    bounded_cap = 176 if work.arm == 's12-four-method-report' else 384
                                    cap = bounded_cap if args.bounded_s12_panels else {
                                        calibrated_desktop: 1152, soft_trial_reserve: 704,
                                    }.get(work.reserve, 1472)
                                    result = schedule.run(work.arm, work.output, work.mapping,
                                                          desktop_kib=work.reserve, bound_mib=cap,
                                                          bounded_soft_trial=args.bounded_s12_panels)
                                next_try[work.identity] = monotonic()+30
                                record('Released', work.arm, 'status', result)
                                if result not in (0, EX_TEMPFAIL):
                                    failures.add(work.identity)
        sleep(2)


if __name__ == '__main__':
    main()
