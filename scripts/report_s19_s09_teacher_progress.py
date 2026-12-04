"""Audit committed S09 teacher replay batches while the matched collection runs."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from report_s19_cube import paired
from report_s19_pose import verify_episodes
from run_s19_guidance_history import digest, read, save


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    root = args.root
    protocol = read(root/'protocol.json')
    attempted = protocol['attempted_seeds']
    batch = protocol['batch']
    outcomes = {arm:{} for arm in ('original','recovery')}
    modes, evidence = {}, {}
    for offset in range(0,len(attempted),batch):
        ids = attempted[offset:offset+batch]
        sources = {arm:root/arm/f'batch_{ids[0]}'/'episodes.json' for arm in outcomes}
        if not all(item.is_file() for item in sources.values()):
            continue
        positions, references = [], []
        for arm, item in sources.items():
            score = read(item)
            trace = item.with_name('accepted.npz')
            if score['arm'] != arm or score['seeds'] != ids or digest(trace) != score['archive_sha256']:
                raise ValueError(f'Unexpected teacher evidence at {item}')
            cases = score['episodes']
            verify_episodes(cases,ids)
            with np.load(trace,allow_pickle=False) as data:
                np.testing.assert_array_equal(data['seeds'],[e['seed'] for e in cases if e['success30']])
                if not np.isfinite(data['qpos']).all() or not data['active'].all():
                    raise ValueError(f'Invalid initial or accepted steps at {item}')
                positions.append(data['qpos'])
            references.append([e['selected_reference'] for e in cases])
            outcomes[arm].update({e['seed']:int(e['success30']) for e in cases})
            evidence[str(item)] = digest(item)
        np.testing.assert_array_equal(*positions)
        np.testing.assert_array_equal(*references)
        modes.update(zip(ids,references[0],strict=True))
    cases = sorted(modes)
    difference = paired(outcomes['recovery'],outcomes['original']) if cases else None
    counts = {arm:sum(outcome.values()) for arm,outcome in outcomes.items()}
    summaries = {mode:{arm:sum(outcome[s] for s in cases if modes[s]==mode)
                      for arm,outcome in outcomes.items()} for mode in sorted(set(modes.values()))}
    save(root/'paired_progress.json',dict(assessed=len(cases),expected=len(attempted),cases=cases,
        original_archived_successes=sum(s in protocol['original_train_seeds'] or
                                       s in protocol['original_validation_seeds'] for s in cases),
        counts=counts, paired=difference, successes_by_pose_mode=summaries, batch_sha256=evidence))
    print(len(cases),'/',len(attempted),counts,flush=True)


if __name__ == '__main__':
    main()
