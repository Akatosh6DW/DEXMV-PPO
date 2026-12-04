"""Resume the ten S03/S04 training seeds and evaluate the original independent panels."""

from argparse import ArgumentParser, Namespace
from contextlib import suppress
from fcntl import LOCK_EX, flock
from hashlib import sha256
from itertools import count
import json
from os import EX_TEMPFAIL, getenv, killpg
from pathlib import Path
from signal import SIGKILL, SIGTERM
import subprocess
from time import sleep

from run_s19_cube_matrix import ROOT, RUNNER, SUITE, execute, recipes
from run_s19_serial_queue import (DESKTOP_RESERVE_KIB, MIN_SWAP_FREE_KIB, S03_NATIVE_ISOLATED_UNIT, S03_NATIVE_UNIT,
                                 S03_NATIVE_NO_SWAP_ENV, S03_NATIVE_PRESSURE_LIMIT, S03_NATIVE_RESERVE_ENV,
                                 S03_CONTROLS_ISOLATED_UNIT, S03_REMAINING_UNIT, S03_REPLAY_MEMORY_LIMIT,
                                 S03_REPLAY_MINIMUM_ENV,
                                 S03_VERIFIED_ISOLATED_UNIT, S03_ZERO_SWAP_LIMITS, admission_status,
                                 s03_zero_swap_budget, SWAP_ADMISSION_ENV, REPLAY_ADMISSION_DIRECTORY,
                                 S03_OVERLAP_PEER_CAPS)
from s19_replay_memory import wait_for_replay_memory


CUBE = SUITE/'S19/cube'
REFERENCE = CUBE/'map_R1/recovery_reference.npz'
S03 = SUITE/'S03'
S04 = SUITE/'S04'
ARMS = {'pure': 'ppo_tuned', 'guided': 'guided_tuned', 'original': 'residual_tuned',
        'recovery_R1': 'residual_tuned'}
S03_REPLAY_RESTART = 'S03 isolated replay restart'
S03_REPLAY_PHASES = {'S03 compilation proof', 'S03 independent replay', S03_REPLAY_RESTART}
NATIVE_STAGES = ('native-panels', 'native-isolated')
VERIFIED_STAGE = 'verified-isolated'
CONTROLS_STAGE = 'controls-isolated'
ISOLATED_STAGES = {VERIFIED_STAGE: S03_VERIFIED_ISOLATED_UNIT, CONTROLS_STAGE: S03_CONTROLS_ISOLATED_UNIT}
_S03_REUSABLE_REPLAY_ADMITTED = False


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def frozen():
    confirmation = S03/'confirmation_protocol.json'
    evaluation = S03/'evaluation_protocol.json'
    protocol = read(evaluation)
    for path in (confirmation, S03/'force_selection.json'):
        if digest(path) != protocol[f'{path.stem}_sha256']:
            raise ValueError(f'Historical S03 source changed: {path}')
    training = {(job['group'], job['seed']): job for job in read(confirmation)['training_jobs']}
    jobs = {(job['group'], job['seed'], job['condition'], job['budget']): job for job in protocol['jobs']}
    if len(jobs) != len(protocol['jobs']):
        raise ValueError('Duplicate S03 independent panel')
    s04 = read(S04/'protocol.json')
    seeds = s04['training_seeds']
    if set(seeds) != {seed for _, seed in training}:
        raise ValueError('S03 and S04 use different training seeds')
    if s04['fresh_test_seeds'] != list(range(s04['fresh_test_seeds'][0],
                                            s04['fresh_test_seeds'][0]+len(s04['fresh_test_seeds']))):
        raise ValueError('S04 requires a contiguous test panel')
    if any(job['benchmark'] != 'B0_nominal' or job['eval_start'] != s04['fresh_test_seeds'][0]
           or job['eval_count'] != len(s04['fresh_test_seeds']) for job in s04['jobs']):
        raise ValueError('S04 jobs do not share the same nominal test panel')
    return training, jobs, s04


def ppo_equivalence(training, jobs, seeds):
    """Share the CPU rerun only after verifying the old recipes and weight bytes."""
    excluded_training = {'group', 'output'}
    excluded_test = excluded_training | {'checkpoint'}
    proof = {}
    for seed in seeds:
        fixed, tuned = (training[arm, seed] for arm in ('ppo_fixed', 'ppo_tuned'))
        if {k: v for k, v in fixed.items() if k not in excluded_training} != {
                k: v for k, v in tuned.items() if k not in excluded_training}:
            raise ValueError(f'Two distinct PPO training recipes for {seed}')
        proof[seed] = {}
        for (arm, number, condition, budget), test in jobs.items():
            if arm != 'ppo_fixed' or number != seed:
                continue
            peer = jobs['ppo_tuned', seed, condition, budget]
            if {k: v for k, v in test.items() if k not in excluded_test} != {
                    k: v for k, v in peer.items() if k not in excluded_test}:
                raise ValueError(f'Two distinct PPO panels for {seed}, {condition}, {budget}')
            if budget not in proof[seed]:
                a, b = (digest(ROOT/entry['checkpoint']) for entry in (test, peer))
                if a != b:
                    raise ValueError(f'Two distinct archived PPO weights for {seed} at {budget}')
                proof[seed][budget] = a
    return proof


def script(name, *args):
    subprocess.run([str(RUNNER), str(ROOT/'scripts'/name), *(str(arg) for arg in args)],
                   cwd=ROOT, check=True)


def s03_replay_cgroup(label):
    if label not in S03_REPLAY_PHASES:
        return None
    try:
        path = next(line[3:] for line in Path('/proc/self/cgroup').read_text().splitlines()
                    if line.startswith('0::'))
        group = Path('/sys/fs/cgroup') / path.lstrip('/')
        if group.name in (S03_REMAINING_UNIT, S03_NATIVE_UNIT, *S03_ZERO_SWAP_LIMITS):
            return group
    except (OSError, StopIteration):
        return None
    return None


def s03_replay_cap_kib(group, minimum):
    if group is None:
        return None
    try:
        cap = int((group/'memory.max').read_text())
    except (OSError, ValueError):
        return None
    if 0 < cap <= S03_REPLAY_MEMORY_LIMIT and cap // 1024 < minimum:
        return cap // 1024
    return None


def no_swap_replay(group):
    if getenv(S03_NATIVE_NO_SWAP_ENV) != '1':
        return False
    if group is None or group.name not in S03_ZERO_SWAP_LIMITS or (group/'memory.swap.max').read_text().strip() != '0':
        raise RuntimeError('The isolated S03 evaluator must have its swap limit set to zero')
    return True


def memory_pressure():
    full = next(line for line in Path('/proc/pressure/memory').read_text().splitlines() if line.startswith('full '))
    return float(full.split()[1].split('=')[1])


def active_zero_swap_budget(group):
    configured = getenv(S03_NATIVE_RESERVE_ENV)
    return s03_zero_swap_budget(group.name, None if configured is None else int(configured))


def wait_for_memory(minimum, label='S03/S04'):
    global _S03_REUSABLE_REPLAY_ADMITTED
    if minimum is None:
        return
    group = s03_replay_cgroup(label)
    managed = label in S03_REPLAY_PHASES and getenv(S03_REPLAY_MINIMUM_ENV) == str(minimum)
    no_swap = managed and no_swap_replay(group)
    swap_minimum = int(getenv(SWAP_ADMISSION_ENV, str(MIN_SWAP_FREE_KIB))) if managed else MIN_SWAP_FREE_KIB
    desktop, cold_forecast, _ = active_zero_swap_budget(group) if no_swap else (DESKTOP_RESERVE_KIB, None, None)
    reusable = (no_swap and label == 'S03 independent replay'
                and group.name in (S03_NATIVE_ISOLATED_UNIT, S03_VERIFIED_ISOLATED_UNIT))
    warmed = reusable and _S03_REUSABLE_REPLAY_ADMITTED
    for attempt in count():
        cap = s03_replay_cap_kib(group, minimum)
        allowed = S03_ZERO_SWAP_LIMITS[group.name][1] if no_swap else minimum-desktop
        if managed and (cap is None or cap > allowed):
            raise RuntimeError('The managed S03 replay no longer has its admitted memory cap')
        meminfo = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        available = int(meminfo['MemAvailable'].split()[0])
        if (managed and label == 'S03 independent replay' and group.name in S03_ZERO_SWAP_LIMITS
                and available < desktop):
            print(f'PAUSE isolated S03 replay with {available} KiB available; releasing the evaluator', flush=True)
            raise SystemExit(EX_TEMPFAIL)
        if cap is None and available >= minimum:
            return
        forecast = min(cap, cold_forecast) if no_swap else cap
        cold_threshold = forecast + desktop if managed else minimum
        status = f'{available} KiB available (cold threshold {cold_threshold} KiB)'
        if cap is not None:
            stats = dict(line.split() for line in (group/'memory.stat').read_text().splitlines())
            full_avg10 = memory_pressure()
            swap_free = int(meminfo['SwapFree'].split()[0])
            anonymous = int(stats['anon']) // 1024
            if warmed:
                # This process runs one compiled condition and checks memory again after each saved batch.
                forecast = min(forecast, anonymous+64*1024)
            # The zero-swap phase has an active watchdog if it exceeds the forecast.
            resident = min(anonymous, forecast)
            projected = available - (forecast - resident)
            reserve = desktop if managed else max(desktop, minimum - cap)
            if (projected >= reserve and (no_swap or swap_free >= swap_minimum)
                    and full_avg10 < (S03_NATIVE_PRESSURE_LIMIT if no_swap else .5)):
                if reusable:
                    _S03_REUSABLE_REPLAY_ADMITTED = True
                return
            status += (f', projected available {projected} KiB (reserve {reserve} KiB), '
                       f'swap free {swap_free} KiB (requirement {0 if no_swap else swap_minimum} KiB), '
                       f'memory pressure {full_avg10}')
        if attempt % 20 == 0:
            print(f'WAIT {label} memory {status}', flush=True)
        sleep(5 if warmed else 15)


def monitored_s03_evaluator(args):
    group = s03_replay_cgroup(S03_REPLAY_RESTART)
    desktop, _, stop_kib = active_zero_swap_budget(group)
    replay_script = 'replay_s19_s03_tests.py'
    if group.name == S03_VERIFIED_ISOLATED_UNIT:
        replay_script = 'replay_s19_s03_checkpoint.py'
    elif group.name == S03_CONTROLS_ISOLATED_UNIT and 'mechanism' in args:
        replay_script = 'replay_s19_s03_controls.py'
    command = [str(RUNNER), str(ROOT/'scripts'/replay_script), *map(str, args)]
    process = subprocess.Popen(command, cwd=ROOT, start_new_session=True)
    try:
        while process.poll() is None:
            available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:'))
            pressure = memory_pressure()
            used_kib = None
            if stop_kib is not None:
                stats = dict(line.split() for line in (group/'memory.stat').read_text().splitlines())
                # Reclaimable model and compiler files are already counted in MemAvailable.
                used_kib = sum(int(stats.get(field, 0)) for field in ('anon', 'shmem', 'kernel'))//1024
            if (available < desktop or pressure >= S03_NATIVE_PRESSURE_LIMIT
                    or (stop_kib is not None and used_kib >= stop_kib)):
                print(f'PAUSE S03 evaluator at {available} KiB available, memory pressure {pressure}, '
                      f'worker anonymous, shared and kernel memory {used_kib} KiB', flush=True)
                return EX_TEMPFAIL
            sleep(.25)
        return process.returncode
    finally:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                killpg(process.pid, SIGTERM)
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    killpg(process.pid, SIGKILL)
                process.wait()


def run_s03_evaluator(args, minimum, *, isolated):
    group = s03_replay_cgroup(S03_REPLAY_RESTART) if isolated else None
    no_swap = isolated and no_swap_replay(group)
    cooperative_stage = next((stage for stage, unit in ISOLATED_STAGES.items() if group is not None and unit == group.name),
                             None)
    while True:
        if no_swap:
            code = monitored_s03_evaluator(args)
            if code == 0:
                return
            if code != EX_TEMPFAIL:
                raise subprocess.CalledProcessError(code, 'isolated S03 replay')
            if cooperative_stage is None:
                wait_for_memory(minimum, S03_REPLAY_RESTART)
            else:
                admit_isolated(cooperative_stage, minimum)
            continue
        try:
            script('replay_s19_s03_tests.py', *args)
            return
        except subprocess.CalledProcessError as error:
            if not isolated or error.returncode != EX_TEMPFAIL:
                raise
            wait_for_memory(minimum, S03_REPLAY_RESTART)


def run_s04(root, seed, s04, minimum_memory, *, available_only=False):
    run_root = root.relative_to(ROOT)
    panels = [('heldout', arm, suffix, steps, 1.) for arm in ARMS for suffix, steps in (
        ('S04', (0, s04['budget'])), ('S04_long', (40_960, 81_920, 122_880, 655_360)))]
    if seed == s04['training_seeds'][0]:
        panels.extend(('zero', arm, 'S04', (0,), 0.) for arm in ('original', 'recovery_R1'))
    for kind, arm, suffix, steps, gain in panels:
        output = run_root/f'{kind}_{arm}_{suffix}'
        if (ROOT/output/'complete.json').exists():
            continue
        if available_only and not (root/arm/'summary.json').is_file():
            continue
        protocol = ROOT/output/'protocol.json'
        save_initial = not protocol.exists() or read(protocol).get('save_initial_states', False)
        evidence = ('--save-initial-states',) if save_initial else ()
        wait_for_memory(minimum_memory)
        script('evaluate_s19_cube.py', '--resume', '--run', run_root/arm, '--output', output,
               '--steps', *steps, '--seed-start', s04['fresh_test_seeds'][0], '--count', len(s04['fresh_test_seeds']),
               '--benchmarks', 'B0_nominal', '--residual-gain', gain, *evidence)


def s03_runs(jobs, seed):
    for arm, group in (*ARMS.items(), ('guided', 'bc'), ('original', 'zero'), ('recovery_R1', 'zero')):
        destination = f's03_{arm}_{group}' if group in ('bc', 'zero') else f's03_{arm}'
        if arm in ('original', 'recovery_R1') and group == 'residual_tuned':
            destination = 's03_original_transfer' if arm == 'original' else 's03_recovery_transfer'
        extras = ('--control', group) if group in ('bc', 'zero') else ()
        for budget in sorted({b for g, s, _, b in jobs if (g, s) == (group, seed)}):
            conditions = [c for g, s, c, b in jobs if (g, s, b) == (group, seed, budget)]
            yield arm, destination, budget, conditions, extras


def verified_isolated_runs(jobs, seed, verify):
    for arm, suffix, budget, conditions, extras in s03_runs(jobs, seed):
        if extras and extras[1] == 'zero':
            continue
        eligible = [condition for condition in conditions if condition != 'mechanism']
        for condition in verify(extras[1] if extras else arm, eligible):
            yield arm, suffix, budget, (condition,), extras


def control_isolated_runs(jobs, seed):
    for arm, suffix, budget, conditions, extras in s03_runs(jobs, seed):
        for condition in conditions:
            if condition == 'mechanism' or extras == ('--control', 'zero'):
                yield arm, suffix, budget, (condition,), extras


def verified_seed_at_reported_boundary(root, seed, runs, jobs):
    """Reuse the published report after checking each completed ordinary panel."""
    from report_s19_s03_progress import check_seed

    report_path = CUBE/'s03_verified_progress.json'
    if not report_path.is_file():
        return False
    report = read(report_path)
    protocol_hash = digest(S03/'evaluation_protocol.json')
    if report.get('evaluation_protocol_sha256') != protocol_hash:
        return False
    recorded = report.get('train_seeds', {}).get(str(seed), {})
    planned = [(f'{condition}/{budget}', 'bc' if extras == ('--control', 'bc') else arm)
               for arm, _, budget, conditions, extras in runs for condition in conditions]
    if not planned:
        return False
    if not all(recorded.get(key, {}).get('arms', {}).get(arm, {}).get('complete') for key, arm in planned):
        return False
    current, _, _ = check_seed(root, seed, jobs, protocol_hash)
    return all(json.loads(json.dumps(current.get(key, {}).get('arms', {}).get(arm))) == recorded[key]['arms'][arm]
               for key, arm in planned)


def admit_isolated(stage, minimum):
    group = s03_replay_cgroup(S03_REPLAY_RESTART)
    if (minimum is None or group is None or group.name != ISOLATED_STAGES[stage] or not no_swap_replay(group)
            or getenv(S03_REPLAY_MINIMUM_ENV) != str(minimum)):
        raise RuntimeError('Start isolated S03 replay with its dedicated zero-swap service and admitted limit')
    _, expected_cap = S03_ZERO_SWAP_LIMITS[group.name]
    desktop, forecast, _ = active_zero_swap_budget(group)
    if s03_replay_cap_kib(group, minimum) != expected_cap or minimum != desktop+forecast:
        raise RuntimeError('Isolated S03 replay requires its registered RAM cap and cold-start forecast')
    def admit(waiting):
        stats = dict(line.split() for line in (group/'memory.stat').read_text().splitlines())
        resident = min(forecast, int(stats['anon'])//1024)
        # MemAvailable already reflects the waiting worker's anonymous memory.
        return admission_status(
            desktop+forecast-resident, min_swap_free=0, pressure_limit=.12, own_unit=group.name,
            bounded_peers=S03_OVERLAP_PEER_CAPS, waiting_peers=waiting)

    wait_for_replay_memory(REPLAY_ADMISSION_DIRECTORY, group.name, S03_OVERLAP_PEER_CAPS, admit,
                           f'S03 {stage} admission')


def run_stage(args, seeds, jobs, s04):
    failed = []
    native = args.stage in NATIVE_STAGES
    isolated = args.stage == 'native-isolated' or args.stage in ISOLATED_STAGES
    for seed in seeds:
        root = CUBE/f's{seed}'
        print(f'START {args.stage} seed {seed}', flush=True)
        try:
            if args.stage == 'curves':
                execution = Namespace(output=CUBE, suite='S03', reference=REFERENCE, retry_interrupted=True)
                paired_recipes = dict(recipes('S03', [seed]))
                for arm in ('recovery_R1', 'original', 'guided', 'pure'):
                    wait_for_memory(args.minimum_memory_kib)
                    print(*execute(execution, arm, paired_recipes[arm]), flush=True)
                run_s04(root, seed, s04, args.minimum_memory_kib)
                script('report_s19_s04_panel.py')
            else:
                from verify_s19_s03_reused_compilation import verified_conditions

                runs = list(s03_runs(jobs, seed))
                if args.stage == VERIFIED_STAGE:
                    runs = list(verified_isolated_runs(jobs, seed, verified_conditions))
                elif args.stage == CONTROLS_STAGE:
                    runs = list(control_isolated_runs(jobs, seed))
                elif native:
                    runs = [run for run in runs if run[0] == 'pure']
                if args.stage == 'native-isolated':
                    runs = [(arm, suffix, budget, (condition,), extras)
                            for arm, suffix, budget, conditions, extras in runs for condition in conditions]
                required_steps = {}
                for arm, _, budget, _, _ in runs:
                    required_steps[arm] = max(budget, required_steps.get(arm, 0))
                for arm, budget in required_steps.items():
                    summary = read(root/arm/'summary.json')
                    if summary['status'] != 'completed' or summary['final_step'] < budget:
                        raise ValueError(f'S03 requires the committed training run for {arm} seed {seed}')
                if args.stage == VERIFIED_STAGE and verified_seed_at_reported_boundary(root, seed, runs, jobs):
                    print(f'REUSE verified ordinary S03 panels for seed {seed}', flush=True)
                    continue
                memory = ('--minimum-memory-kib', args.minimum_memory_kib) if args.minimum_memory_kib else ()
                for arm, suffix, budget, conditions, extras in runs:
                    proof_arm = extras[1] if extras else arm
                    ordinary = [condition for condition in conditions if condition != 'mechanism']
                    verified = list(verified_conditions(proof_arm, ordinary)) if proof_arm != 'zero' else []
                    if (native or args.stage == VERIFIED_STAGE) and set(verified) != set(conditions):
                        raise ValueError('The low-memory phase requires verified evaluators')
                    reusable = ordinary if proof_arm in ('original', 'recovery_R1') else verified
                    contact_reuse = ('--reuse-audit-loads', *verified) if verified else ()
                    compile_reuse = ('--reuse-compilation', *reusable) if reusable else ()
                    replay = ('--run', root/arm, '--output', root/suffix, '--budget', budget, '--condition',
                              *conditions, '--preview-first-block', *extras, *memory, *compile_reuse, *contact_reuse)
                    run_s03_evaluator(replay, args.minimum_memory_kib, isolated=isolated)
                if args.stage in ('panels', CONTROLS_STAGE):
                    script('report_s19_s03_transfer.py', '--seed', seed, '--conditions',
                           *dict.fromkeys(c for g, s, c, _ in jobs if g == 'residual_tuned' and s == seed),
                           '--mapped', root/'s03_recovery_transfer', '--original', root/'s03_original_transfer',
                           '--output', root/'paired_S03_full.json', '--replace')
                script('report_s19_s03_progress.py')
        except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as error:
            print(f'INCOMPLETE {args.stage} seed {seed}: {error}', flush=True)
            failed.append(seed)
            if isolated:
                break
    if failed:
        raise RuntimeError(f'{args.stage} incomplete for training seeds {failed}')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('audit', 'curves', 'ready-curves', 'panels', *NATIVE_STAGES, *ISOLATED_STAGES),
                        required=True)
    parser.add_argument('--seeds', type=int, nargs='+', help='Prioritize a subset of the original training seeds')
    parser.add_argument('--minimum-memory-kib', type=int, help='Wait for available memory before launching physics')
    args = parser.parse_args()
    training, jobs, s04 = frozen()
    seeds = args.seeds or s04['training_seeds']
    if len(set(seeds)) != len(seeds) or not set(seeds) <= set(s04['training_seeds']):
        parser.error('Choose distinct S03/S04 training seeds from the frozen protocol')
    if args.minimum_memory_kib is not None and args.minimum_memory_kib <= 0:
        parser.error('Available memory threshold must be positive')
    proof = ppo_equivalence(training, jobs, seeds)
    if args.stage == 'audit':
        panels = sum(len(conditions) for seed in seeds
                     for _, _, _, conditions, _ in s03_runs(jobs, seed))
        print(json.dumps(dict(seeds=seeds, archived_s03_jobs=len(jobs),
                              verified_fixed_tuned_ppo_checkpoints=proof, unique_s19_s03_panels=panels,
                              archived_s04_jobs=len(s04['jobs']), s04_checkpoints_per_online_arm=6), indent=2))
        return
    if args.stage == 'ready-curves':
        for seed in seeds:
            run_s04(CUBE/f's{seed}', seed, s04, args.minimum_memory_kib, available_only=True)
        script('report_s19_s04_panel.py')
        return
    if args.stage in ISOLATED_STAGES:
        admit_isolated(args.stage, args.minimum_memory_kib)
    # The panels read completed weights and only write S03 evaluation outputs.
    lock_path = '.s03_panels.lock' if args.stage in ('panels', *NATIVE_STAGES, *ISOLATED_STAGES) else '.s03_s04_run.lock'
    with (CUBE/lock_path).open('a') as lock:
        flock(lock, LOCK_EX)
        run_stage(args, seeds, jobs, s04)


if __name__ == '__main__':
    main()
