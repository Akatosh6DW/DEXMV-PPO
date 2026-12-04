"""Replay S03 checkpoints without initializing parameters that will be replaced."""

from pathlib import Path
import sys
from unittest.mock import patch

import replay_s19_s03_tests as replay
from run_s19_guidance_history import read


def use_checkpoint_network(evaluate):
    from train_orca_comparison import network_factory

    scope = evaluate.__globals__
    original = scope['initialize_matched']

    def initialize(env, seed, std):
        job = read(Path(sys.argv[sys.argv.index('--job')+1]))
        if not job.get('checkpoint'):
            return original(env, seed, std)
        architecture = network_factory(observation_size={'state': (123,), 'privileged_state': (140,)},
                                       action_size=17)
        # The historical evaluator still validates and loads the frozen checkpoint.
        return architecture, None

    scope['initialize_matched'] = initialize
    return evaluate


def main():
    original = replay.replay_evaluator

    def evaluator(*args, **kwargs):
        return use_checkpoint_network(original(*args, **kwargs))

    with patch.object(replay, 'replay_evaluator', evaluator):
        replay.main()


if __name__ == '__main__':
    main()
