"""Resume each archived S13 push extension from its complete physical episodes."""

from argparse import ArgumentParser
from fcntl import LOCK_EX, flock
from pathlib import Path
import sys
from unittest.mock import patch

from resume_s19_s13_e1 import episode_runner, release, write_json
import run_s19_s13 as study
from s13_runtime import digest
from s19_ppo_resume import instrument


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=study.EXTENSIONS, required=True)
    args = parser.parse_args()
    study.OUTPUT.mkdir(parents=True, exist_ok=True)
    directory = study.OUTPUT/args.stage
    extension, _ = study.stage_command(args.stage, directory)
    source_paths = [Path(module.__file__) for module in (extension, study)]
    source_paths += [Path(__file__), Path(__file__).with_name('resume_s19_s13_e1.py'),
                     Path(__file__).with_name('s13_runtime.py'), study.ARCHIVE/args.stage/'grid.json']
    sources = {source.name: digest(source) for source in source_paths}
    simulate = episode_runner(directory/'episode_commits', sources, extension.episode)
    original = extension.main

    def run_extension():
        resumable, _ = instrument(original, (
            ('a.output.mkdir(parents=True,exist_ok=False)', 'a.output.mkdir(parents=True,exist_ok=True)'),
            ('            subset=[r for r in rows', '            del rt\n            release()\n            subset=[r for r in rows'),
        ), episode=simulate, release=release, write_json=write_json)
        resumable()

    registered, _ = instrument(study.main, (
        ('    if directory.exists():\n', "    if directory.exists() and args.stage not in EXTENSIONS:\n"),
    ))
    with (directory.with_suffix('.lock').open('a') as lock,
          patch.object(extension, 'main', run_extension),
          patch.object(sys, 'argv', [str(study.__file__), '--stage', args.stage])):
        flock(lock, LOCK_EX)
        registered()


if __name__ == '__main__':
    main()
