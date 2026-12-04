"""Replay the S15 registration with matched original and mapped reference arms."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import time_ns

from run_s15_registered import OUT as ARCHIVE, ROOT, digest, jobs, validate_completed


S19 = ROOT/'artifacts/orca_benchmark_suite/S19'
ARMS = ('recovery', 'nominal', 'residual', 'guided', 'ppo')


def reference_aliases(fit):
    methods = json.loads(fit.read_text())['methods']
    references = {}
    for arm in ('nominal', 'recovery'):
        path = fit.with_name(f'{arm}_reference.npz')
        reference = path.read_bytes()
        if sha256(reference).hexdigest() != methods[arm]['ref_sha256']:
            raise ValueError(f'Mapped S15 reference differs from its fit: {path}')
        references[arm] = reference
    return {'nominal': 'recovery'} if references['nominal'] == references['recovery'] else {}


def load_archive():
    """Verify the registration against its original sources for S19 comparisons."""
    path = ARCHIVE/'protocol.json'
    if digest(path) != (ARCHIVE/'protocol.sha256').read_text().strip():
        raise ValueError('S15 protocol changed after freezing')
    manifest = json.loads(path.read_text())
    if manifest['jobs'] != jobs():
        raise ValueError('S15 planned commands changed')
    snapshot = ARCHIVE.parent/'B01_base_guided_transition_s16001/sources'
    archived_sources = {'scripts/orca_guidance_recheck.py', 'scripts/train_orca_guidance_recheck.py'}
    for name, expected in manifest['hashes'].items():
        source = ROOT/name
        if name in archived_sources and digest(source) != expected:
            source = snapshot/source.name
        if digest(source) != expected:
            raise ValueError(f'Frozen S15 input or source changed: {name}')
    return manifest


def run(archive, method, repeat, fit, *, base_only=False, adapt_only=False):
    mapped = method in ('recovery', 'nominal')
    family = 'residual' if mapped else method
    parents = [job for job in archive['jobs'].values() if job['repeat'] == repeat and job['method'] == family]
    base = None
    for job in sorted(parents, key=lambda row: row['stage'] == 'adapt'):
        output = S19/'S15'/'repeats'/f'r{repeat}'/method/job['stage']
        if job['stage'] == 'base':
            base = output/f"step_{job['steps'][-1]:09d}/params.pkl"
            if adapt_only:
                validate_completed(output, job)
                print('VERIFIED PARENT', base, flush=True)
                continue
        elif base_only:
            continue
        args = job['args'][1:]
        if len(args) % 2:
            raise ValueError('Expected the original paired option/value recipe')
        options = dict(zip(args[::2], args[1::2]))
        options.pop('--input')
        options['--output'] = str(output)
        if job['stage'] == 'adapt':
            options.pop('--train-condition')
            options['--base-checkpoint'] = str(base)
        command = [sys.executable, str(ROOT/'scripts/train_s19_s15.py')]
        for name, value in options.items():
            command.extend([name, value])
        if mapped:
            command.extend(['--fit', str(fit), '--map-mode', method])
        if (output/'summary.json').is_file():
            validate_completed(output, job)
            print('EXISTING', output, flush=True)
            continue
        if output.exists():
            if (output/'s19_resume.json').is_file():
                command.append('--resume')
            elif (output/'ppo_state.pkl').exists():
                raise ValueError(f'Saved S15 PPO state is missing its recipe: {output}')
            else:
                interrupted = output.with_name(f'{output.name}.interrupted.{time_ns()}')
                output.rename(interrupted)
                print('PRESERVED', interrupted, flush=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.with_suffix('.log').open('a') as log:
            print('START', output, flush=True)
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        validate_completed(output, job)
        print('COMPLETE', output, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, default=S19/'S14/map_R1/fit.json')
    parser.add_argument('--repeat', nargs='+', type=int, choices=(1, 2, 3), default=(1, 2, 3))
    parser.add_argument('--method', nargs='+', choices=ARMS, default=ARMS)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument('--base-only', action='store_true',
                        help='Run only the frozen base stage so adaptation can use a separate memory allocation')
    stages.add_argument('--adapt-only', action='store_true',
                        help='Verify the completed base and run only its registered adaptation')
    parser.add_argument('--audit-archive', action='store_true')
    args = parser.parse_args()
    protocol = load_archive()
    if args.audit_archive:
        print(f'Verified {len(protocol["jobs"])} registered S15 jobs and {len(protocol["hashes"])} source hashes')
        if args.fit.is_file():
            print(f'Byte-identical S15 reference aliases: {reference_aliases(args.fit)}')
        return
    if set(args.method).intersection(('nominal', 'recovery')) and not args.fit.is_file():
        parser.error('Need the frozen contact_v2 reference fit before training the mapped arm')
    aliases = reference_aliases(args.fit) if 'nominal' in args.method else {}
    methods = dict.fromkeys(aliases.get(method, method) for method in args.method)
    for repeat in args.repeat:
        for method in methods:
            run(protocol, method, repeat, args.fit.resolve(), base_only=args.base_only, adapt_only=args.adapt_only)


if __name__ == '__main__':
    main()
