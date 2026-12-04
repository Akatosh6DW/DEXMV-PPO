"""Continue the paired S16 course and full-open held-out panels."""

from argparse import ArgumentParser
from os import EX_TEMPFAIL, EX_UNAVAILABLE, environ
from pathlib import Path
from runpy import run_path
from subprocess import check_output, run
import sys
from time import sleep

OUTPUT = Path(__file__).resolve().parents[1]
RUNTIME = OUTPUT.parents[2]/'queue_scripts/runtime'
sys.path[:0] = [str(RUNTIME), str(RUNTIME.parents[4]/'scripts')]

import schedule
from staged_s05_overlap import admission


UNIT = 'dexmv-s19-s16-compact-nominal.service'
S15 = 'dexmv-s19-s15-early-repeat.service'
RESIDUAL_QUEUE = 's19-s16-compact-phase-queue.service'
LIMIT = 704
# The measured nominal playback peaked at 563 MiB in its cgroup.
NOMINAL_LIMIT = 640
# PPO replays in the same compact evaluator have peaked below 580 MiB.
PPO_COMPACT_LIMIT = 672
RESERVE = 2304 * 1024
# The replay watchdog still enforces the full desktop reserve while running.
COMPACT_PROJECTED_RESERVE = 2176 * 1024
SUPERVISOR = RUNTIME/'s16_overlap_probe.py'


def panel_jobs():
    for phase in (2, 3):
        for step in (10240, 20480):
            for condition in ('push960', 'nominal'):
                for series in ('open', 'curriculum'):
                    yield series, phase, condition, step


def registered_ppo_panels():
    runner = schedule.OUTPUT.parent/'S17/F01_registered/reproduction/python_cpu'
    reporter = schedule.ROOT/'scripts/report_s19_s16_curriculum_progress.py'
    env = dict(environ, OPENBLAS_NUM_THREADS='1', JAX_PLATFORMS='cpu',
               JAX_DEFAULT_MATMUL_PRECISION='highest', JAX_PMAP_SHMAP_MERGE='false')
    for phase in (1, 2, 3):
        for series in ('open', 'curriculum'):
            pending = check_output([str(runner), '-B', str(reporter), '--print-checkpoint-plan',
                                    'ppo', series, str(phase)], cwd=schedule.ROOT, env=env, text=True)
            for line in pending.splitlines():
                condition, steps = line.split('\t')
                for step in map(int, steps.split()):
                    yield series, phase, condition, step


def registered_archive_and_wide_panels():
    runner = schedule.OUTPUT.parent/'S17/F01_registered/reproduction/python_cpu'
    reporter = schedule.ROOT/'scripts/report_s19_s16_curriculum_progress.py'
    env = dict(environ, OPENBLAS_NUM_THREADS='1', JAX_PLATFORMS='cpu',
               JAX_DEFAULT_MATMUL_PRECISION='highest', JAX_PMAP_SHMAP_MERGE='false')
    command = [str(runner), '-B', str(reporter)]
    pending = check_output([*command, '--print-missing-replay-plan'], cwd=schedule.ROOT, env=env, text=True)
    rows = (line.split('\t') for line in pending.splitlines())
    # Complete the four-arm wide-approach comparison while all its weights are ready.
    for arm, series, phase, summary in sorted(rows, key=lambda row: row[1] != 'approach-wide'):
        if (arm != 'historical' and series != 'approach-wide') or not Path(summary).is_file():
            continue
        checkpoints = check_output([*command, '--print-checkpoint-plan', arm, series, phase],
                                   cwd=schedule.ROOT, env=env, text=True)
        for line in checkpoints.splitlines():
            condition, steps = line.split('\t')
            for step in map(int, steps.split()):
                yield arm, (series, int(phase), condition, step)


def populated(unit):
    group = schedule.PARENT_GROUP.with_name(unit)
    try:
        return 'populated 1' in (group/'cgroup.events').read_text().splitlines()
    except FileNotFoundError:
        return False


def launch(panel, limit, arm):
    series, phase, condition, step = panel
    prefix = 'S16_compact' if arm == 'residual' else f'S16_compact_{arm}'
    log = OUTPUT/f'{prefix}_{series}_p{phase}_{condition}_{step}.log'
    replay = 'cross-phase' if arm == 'residual' else f'{arm}-cross-phase'
    projected_reserve = COMPACT_PROJECTED_RESERVE if limit < LIMIT else RESERVE
    soft_limit = {NOMINAL_LIMIT: 608, PPO_COMPACT_LIMIT: 620, LIMIT: 648}[limit]
    command = [
        'systemd-run', '--user', '--wait', '--collect', f'--unit={UNIT}',
        f'--working-directory={schedule.ROOT}', f'--property=MemoryMax={limit}M',
        f'--property=MemoryHigh={soft_limit}M',
        '--property=MemorySwapMax=0', '--property=Nice=6',
        f'--property=StandardOutput=append:{log}', f'--property=StandardError=append:{log}',
        f'--setenv=PYTHONPATH={RUNTIME}:{schedule.ROOT}/scripts', '--', '/usr/bin/python3', '-B',
        str(SUPERVISOR), '--replay', replay, '--series', series, '--phase', str(phase),
        '--condition', condition, '--step', str(step), '--memory-mib', str(limit),
        '--projected-desktop-mib', str(projected_reserve//1024), '--shared-admission',
    ]
    return run(command, cwd=schedule.ROOT, check=False).returncode


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument('--ppo-qualification', action='store_true',
                          help='Replay the first PPO open-start checkpoint after verifying the archived control')
    commands.add_argument('--ppo-matrix', action='store_true',
                          help='Replay the remaining registered PPO open-start and curriculum checkpoints')
    commands.add_argument('--audit-ppo-matrix', action='store_true',
                          help='Print the current missing PPO checkpoint panels without starting replay')
    commands.add_argument('--archive-and-wide', action='store_true',
                          help='Fill the archived PPO and wide-approach panels with available weights')
    commands.add_argument('--audit-archive-and-wide', action='store_true',
                          help='Print the pending archived PPO and wide-approach panels')
    args = parser.parse_args()
    if args.audit_ppo_matrix:
        for panel in registered_ppo_panels():
            print(*panel, sep='\t', flush=True)
        return
    if args.audit_archive_and_wide:
        for arm, panel in registered_archive_and_wide_panels():
            print(arm, *panel, sep='\t', flush=True)
        return
    arm = 'residual'
    panels = panel_jobs()
    if args.ppo_qualification:
        arm = 'ppo'
        panels = [('open', 1, 'nominal', 10240)]
    elif args.ppo_matrix:
        arm = 'ppo'
        if populated(RESIDUAL_QUEUE):
            print('Waiting for the active S16 residual queue to release its replay slot', flush=True)
        while populated(RESIDUAL_QUEUE):
            sleep(15)
        panels = registered_ppo_panels()
    s02 = run_path(str(schedule.OUTPUT/'queue_scripts/s02-half-gain-isolated.py'))
    s15 = run_path(str(schedule.OUTPUT/'queue_scripts/s15_adapt_resume_queue.py'))
    s13 = run_path(str(RUNTIME/'s13_e1_bounded.py'))
    jobs = registered_archive_and_wide_panels() if args.archive_and_wide else ((arm, panel) for panel in panels)
    for arm, panel in jobs:
        series, phase, condition, step = panel
        result = OUTPUT/arm/series/f'p{phase}'/condition/f'step_{step:09d}'/'episodes.json'
        previous = None
        compact_limit = PPO_COMPACT_LIMIT if arm in ('ppo', 'historical') else None
        if arm == 'residual' and condition == 'nominal':
            compact_limit = NOMINAL_LIMIT
        while not result.is_file():
            limit = LIMIT
            if populated(UNIT):
                ready, status = False, 'waiting for the current S16 allocation'
            elif s02['queued_repeat_can_start'](schedule.PARENT_GROUP):
                ready, status = False, 'giving the waiting S02 cube worker the next allocation'
            elif s15['queued_s15_training_can_start']():
                ready, status = False, 'giving the waiting S15 training the next allocation'
            elif s13['checkpoint_handoff_ready']():
                ready, status = False, 'keeping the next committed replay slot open for S13'
            else:
                ready, status = admission(LIMIT, RESERVE, {S15: 1536*1024**2})
                if not ready and compact_limit is not None:
                    limit = compact_limit
                    ready, status = admission(limit, COMPACT_PROJECTED_RESERVE, {S15: 1536*1024**2})
                status += f' worker_limit={limit} MiB'
            if status != previous:
                print(panel, status, flush=True)
                previous = status
            if not ready:
                sleep(15)
                continue
            code = launch(panel, limit, arm)
            if code in (EX_TEMPFAIL, EX_UNAVAILABLE) or (code and populated(UNIT)):
                if limit < LIMIT:
                    # A smaller trial may yield before its next commit. Give
                    # this panel the normal budget on the following admission.
                    compact_limit = None
                sleep(20)
                continue
            if code or not result.is_file():
                raise RuntimeError(f'S16 panel {panel} exited with {code} before completion')
        print(panel, 'completed', result, flush=True)


if __name__ == '__main__':
    main()
