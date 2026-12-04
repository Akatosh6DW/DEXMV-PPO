"""Restore S13-S19 artifact groups from the GitHub Release snapshot.

Downloads each part, checks its SHA-256 against release/<tag>.json before use, and
streams the verified parts through zstd into a tar reader with the safe 'data' filter
(no absolute paths, no escaping links). Peak extra disk use is one part.

    python3 scripts/restore_s19_snapshot.py --groups s19-core s13-s18-core
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import threading
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
# The original workspace stored some symlinks as absolute paths into its artifact tree.
ORIGINAL_BASE = '/home/ll/SRTP/DEXMV-PPO/artifacts/orca_benchmark_suite/'


def relocate_links(member, path):
    """Rewrite absolute links into the original artifact tree as relative links, then apply 'data'."""
    if member.issym() and member.linkname.startswith(ORIGINAL_BASE):
        target = member.linkname[len(ORIGINAL_BASE):]
        member = member.replace(linkname=os.path.relpath(target, os.path.dirname(member.name)), deep=False)
    return tarfile.data_filter(member, path)


def fetch(url, target):
    with urllib.request.urlopen(url) as response, target.open('wb') as stream:
        shutil.copyfileobj(response, stream, 1 << 20)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def restore(manifest, group, work):
    spec = manifest['groups'][group]
    target = ROOT / spec['tar_root']
    target.mkdir(parents=True, exist_ok=True)
    base = f"https://github.com/{manifest['repository']}/releases/download/{manifest['tag']}/"
    zstd = subprocess.Popen(['zstd', '-dc', '--long=27'], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    failure = []

    def feed():
        try:
            for part in spec['parts']:
                path = work / part['name']
                fetch(base + part['name'], path)
                if path.stat().st_size != part['bytes'] or sha256(path) != part['sha256']:
                    raise RuntimeError(f"checksum mismatch: {part['name']}")
                with path.open('rb') as stream:
                    shutil.copyfileobj(stream, zstd.stdin, 1 << 20)
                path.unlink()
                print(group, 'verified', part['name'], flush=True)
        except BaseException as error:
            failure.append(error)
        finally:
            zstd.stdin.close()

    writer = threading.Thread(target=feed, daemon=True)
    writer.start()
    try:
        with tarfile.open(fileobj=zstd.stdout, mode='r|') as archive:
            archive.extractall(target, filter=relocate_links)
    except BaseException:
        zstd.kill()
        raise
    writer.join()
    if failure or zstd.wait() != 0:
        raise RuntimeError(f'{group} failed: {failure}')
    print(group, 'restored', spec['file_count'], 'files into', target, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='s19-snapshot-2026-12-04')
    parser.add_argument('--groups', nargs='+', default=['s19-core', 's13-s18-core'])
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'release' / f'{args.tag}.json').read_text())
    with tempfile.TemporaryDirectory() as work:
        for group in args.groups:
            restore(manifest, group, Path(work))


if __name__ == '__main__':
    main()
