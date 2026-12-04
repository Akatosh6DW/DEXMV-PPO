"""Resume the frozen S16 evaluator at its native batch boundaries."""

from unittest.mock import patch

import evaluate_s19_s16_curriculum as historical
from s19_ppo_resume import instrument
from train_orca_comparison import network_factory


def checked_prefix(path, binding):
    if not path.is_file():
        return [], []
    saved = historical.read(path)
    initial, episodes = saved['initial_qpos'], saved['episodes']
    count = len(episodes)
    seeds = binding['seeds']
    metric = historical.METRICS[binding['condition']]
    if (saved['binding'] != binding or len(initial) != count
            or not 0 < count <= len(seeds)
            or (count != len(seeds) and count % binding['batch'])
            or [episode['seed'] for episode in episodes] != seeds[:count]
            or any(type(episode[metric]) is not bool for episode in episodes)):
        raise ValueError(f'S16 saved batch does not match its frozen prefix: {path}')
    return episodes, initial


def resumable_panel():
    evaluate, _ = instrument(historical.panel, (
        ('    if not result.is_file():\n',
         "    progress = folder/'replay_progress.json'\n"
         '    if not result.is_file():\n'),
        ('        episodes, initial = [], []\n'
         '        for ids, step in replay:\n',
         '        episodes, initial = checked_prefix(progress, binding)\n'
         '        completed = len(episodes)\n'
         '        for start, (ids, step) in enumerate(replay):\n'
         '            if start*BATCH < completed:\n'
         '                continue\n'),
        ('            initial.extend(qpos.tolist())\n',
         '            initial.extend(qpos.tolist())\n'
         '            save(progress, dict(binding=binding, initial_qpos=initial, episodes=episodes))\n'),
        ("    return {row['seed']: int(row[metric]) for row in report['episodes']}, report['initial_qpos']\n",
         '    progress.unlink(missing_ok=True)\n'
         "    return {row['seed']: int(row[metric]) for row in report['episodes']}, report['initial_qpos']\n"),
    ), checked_prefix=checked_prefix)
    return evaluate


def checkpoint_network(_env, _seed, _std):
    # The panel evaluator reads the parameters from the registered checkpoint.
    network = network_factory(observation_size={'state': (123,), 'privileged_state': (140,)},
                              action_size=17)
    return network, None


def main():
    with patch.object(historical, 'panel', resumable_panel()), patch.object(historical, 'INITIALIZE', checkpoint_network):
        historical.main()


if __name__ == '__main__':
    main()
