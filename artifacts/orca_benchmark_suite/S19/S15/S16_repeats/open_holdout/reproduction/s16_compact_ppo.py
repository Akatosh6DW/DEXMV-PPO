"""Replay the registered S16 PPO controller with the compact evaluator."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import s16_compact_cross_phase as compact
from run_s16_curriculum import IncrementalControl


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('--arm', choices=('ppo', 'historical'), default='ppo')
    parser.add_argument('--series', choices=tuple(compact.compact.SERIES), required=True)
    parser.add_argument('--phase', choices=(1, 2, 3), type=int, required=True)
    parser.add_argument('--condition', choices=tuple(compact.METRICS), required=True)
    parser.add_argument('--step', choices=compact.STEPS, type=int, required=True)
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    args.qualification_series = 'curriculum'
    args.qualification_phase = 1
    args.qualification_step = 10240
    if (args.series, args.phase, args.step) == ('curriculum', 1, 10240):
        parser.error('Choose a target other than the archived qualification panel')

    original_environment = compact.compact.make_env
    original_runtime = compact.runtime_binding

    def native_ppo(task, model, _mode, reference, **configuration):
        return IncrementalControl(original_environment(task, model, 'pure', reference, **configuration))

    def runtime():
        return dict(original_runtime(), controller_adapter_sha256=compact.compact.digest(Path(__file__)))

    with patch.object(compact.compact, 'make_env', native_ppo), patch.object(compact, 'runtime_binding', runtime):
        compact.main(args)


if __name__ == '__main__':
    main()
