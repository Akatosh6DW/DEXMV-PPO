"""Stream S13-S19 artifacts into GitHub Release parts without staging whole archives.

Maintainer-only. Each group is `tar | zstd`, cut into fixed-size parts; every part is
hashed, uploaded, then deleted, so peak local disk use is one part. The manifest written
to release/ is what scripts/restore_s19_snapshot.py verifies against.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'artifacts/orca_benchmark_suite'
OLD = ('S13', 'S14', 'S15', 'S16', 'S17', 'S18')
GROUPS = {
    's19-core': ('S19 weights, per-episode replays, summaries, logs, models and source snapshots (no npz)', ('S19',), False),
    's13-s18-core': ('S13-S18 weights, replays, summaries, logs, models and source snapshots (no npz)', OLD, False),
    's19-npz': ('S19 per-step trajectories and learning samples (npz)', ('S19',), True),
    's13-s18-npz': ('S13-S18 per-step trajectories and learning samples (npz)', OLD, True),
}


def members(tops, npz):
    out = []
    for top in tops:
        for path in sorted((BASE / top).rglob('*')):
            if '__pycache__' in path.parts or path.suffix == '.pyc':
                continue
            if path.is_dir() and not path.is_symlink():
                continue
            if (path.suffix == '.npz') == npz:
                out.append(str(path.relative_to(BASE)))
    return out


def upload(tag, part):
    for attempt in range(6):
        if subprocess.run(['gh', 'release', 'upload', tag, str(part), '--clobber'], cwd=ROOT).returncode == 0:
            return
        time.sleep(30 * (attempt + 1))
    raise RuntimeError(f'upload failed: {part.name}')


def publish(group, tag, part_bytes, work, manifest):
    description, tops, npz = GROUPS[group]
    files = members(tops, npz)
    listing = work / f'{group}.files'
    listing.write_text('\n'.join(files) + '\n')
    raw = sum(os.lstat(BASE / name).st_size for name in files)
    tar = subprocess.Popen(['tar', '-C', str(BASE), '--no-recursion', '--warning=no-file-changed',
                            '--ignore-failed-read', '-cf', '-', '-T', str(listing)], stdout=subprocess.PIPE)
    zstd = subprocess.Popen(['zstd', '-q', '-T2', '-10', '--long=27', '-c'], stdin=tar.stdout,
                            stdout=subprocess.PIPE)
    tar.stdout.close()
    parts, index = [], 0
    while True:
        part = work / f'{tag}.{group}.tar.zst.part{index:03d}'
        digest, size = hashlib.sha256(), 0
        with part.open('wb') as stream:
            while size < part_bytes:
                chunk = zstd.stdout.read(min(1 << 20, part_bytes - size))
                if not chunk:
                    break
                stream.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        if size == 0:
            part.unlink()
            break
        upload(tag, part)
        part.unlink()
        parts.append({'name': part.name, 'bytes': size, 'sha256': digest.hexdigest()})
        print(group, part.name, size, flush=True)
        index += 1
    if zstd.wait() != 0 or tar.wait() not in (0, 1):
        raise RuntimeError(f'{group}: archive pipeline failed')
    manifest['groups'][group] = {'description': description, 'tar_root': 'artifacts/orca_benchmark_suite',
                                 'file_count': len(files), 'raw_bytes': raw, 'compression': 'zstd --long=27',
                                 'parts': parts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='s19-snapshot-2026-12-04')
    parser.add_argument('--groups', nargs='+', default=list(GROUPS))
    parser.add_argument('--part-mib', type=int, default=400)
    parser.add_argument('--work', type=Path, required=True)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    path = ROOT / 'release' / f'{args.tag}.json'
    manifest = json.loads(path.read_text()) if path.exists() else {
        'tag': args.tag, 'repository': 'Akatosh6DW/DEXMV-PPO', 'groups': {}}
    for group in args.groups:
        if group in manifest['groups']:
            print('skip existing', group)
            continue
        publish(group, args.tag, args.part_mib << 20, args.work, manifest)
        path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
