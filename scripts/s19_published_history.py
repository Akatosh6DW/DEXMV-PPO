"""Read historical physical outcomes and verified CPU resets in the published S19 snapshot."""
import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'docs/experiments/S19/新机三组初态核验_20261206.json'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def cpu_anchors(task):
    spec = read(EVIDENCE)['tasks'][task]
    anchors = {}
    for condition, row in spec['reset_anchors'].items():
        path = ROOT / row['cpu_file']
        protocol_file = path.parent/'protocol.json'
        if digest(path) != row['cpu_sha256'] or digest(protocol_file) != row['cpu_protocol_sha256']:
            raise ValueError(f'Published reset evidence changed at {path}')
        protocol = read(protocol_file)
        if (protocol['task'] != task or condition not in protocol['benchmark']
                or protocol['training_backend'] != 'cpu' or protocol['evaluation_backend'] != 'cpu'
                or not protocol['save_initial_states'] or not 0 <= row['max_gpu_cpu_qpos_difference'] <= 1e-7):
            raise ValueError(f'Incorrect reset comparison for {condition}')
        with np.load(path, allow_pickle=False) as original:
            np.testing.assert_array_equal(original['seeds'], protocol['seeds'])
            pos = original['qpos']
            if pos.shape != (row['cases'], 24) or not np.isfinite(pos).all():
                raise ValueError(f'Invalid CPU reset shape or value in {path}')
            anchors[condition] = pos
    return anchors


def historical_pad(protocol, archive):
    """Recheck published per-case labels and each policy binding, using the existing CPU selection."""
    evidence = read(EVIDENCE)
    task = archive.name
    spec = evidence['tasks'][task]
    manifest_path = ROOT/'release/developer_manifest.json'
    if digest(manifest_path) != evidence['release_manifest_sha256']:
        raise ValueError('Legacy release manifest changed')
    files = read(manifest_path)['files']
    def checked(path):
        if digest(path) != files[str(path.relative_to(ROOT))]['sha256']:
            raise ValueError(f'Published file changed: {path}')
        return path

    checked(archive/'protocol.json')
    # The exact manifest encoding is significant to the registered input hash.
    inputs = spec['original_input_manifest']
    payload = (json.dumps(inputs, indent=2, ensure_ascii=False)+'\n').encode()
    if sha256(payload).hexdigest() != protocol['input_manifest_sha256']:
        raise ValueError('Historical input manifest differs from the frozen protocol')
    for name, expected in inputs.items():
        if digest(ROOT/name) != expected:
            raise ValueError(f'Historical input differs at {name}')
    selection = archive.parent/'S19'/task/'formal/selection.json'
    if digest(selection) != spec['cpu_selection_sha256']:
        raise ValueError('CPU selection differs from the December 4 release')
    verification = read(checked(archive/'report/verification.json'))
    if verification['selection_sha256'] != spec['published_selection_sha256'] or not verification['paired_initial_states']:
        raise ValueError('Historical verification does not bind the published selection')
    cases = defaultdict(list)
    with checked(archive/'report/episodes.csv').open() as stream:
        for row in csv.DictReader(stream):
            cases[row['benchmark'], row['run']].append(row)
    with checked(archive/'report/policy_summary.csv').open() as stream:
        summaries = {(row['benchmark'],row['run']):row for row in csv.DictReader(stream)}
    if (cases.keys() != summaries.keys() or len(cases) != verification['jobs']
            or sum(map(len, cases.values())) != verification['total_test_episodes']):
        raise ValueError('Historical episode and panel inventories differ')
    panels = {}
    for (condition, name), rows in cases.items():
        cfg = read(checked(archive/'eval'/condition/name/'run_config.json'))
        if cfg['checkpoint'] and digest(checked(Path(cfg['checkpoint']))) != cfg['checkpoint_sha256']:
            raise ValueError(f'Historical policy differs at {condition}/{name}')
        if digest(Path(cfg['model'])) != cfg['model_sha256'] or digest(Path(cfg['reference'])) != cfg['reference_sha256']:
            raise ValueError(f'Historical scene or reference differs at {condition}/{name}')
        expected_seeds = protocol['test_seeds'][:32] if condition in protocol['benchmarks'][1:] else protocol['test_seeds']
        if (cfg['eval_count'] != len(expected_seeds) or cfg['eval_start'] != expected_seeds[0]
                or [int(row['seed']) for row in rows] != expected_seeds):
            raise ValueError(f'Historical evaluation seeds changed at {condition}/{name}')
        n_pass = 0
        for row in rows:
            passed = (float(row['pad_hold_sec']) >= 30 and row['final_valid'] == 'True'
                      and row['forbidden'] == 'False' and float(row['penetration_m']) <= .003)
            if task == 'S08':
                passed = passed and float(row['initial_penetration_m']) <= .001
            if row['success30'] != str(passed):
                raise ValueError(f"Physical record disagrees for {condition}/{name}/{row['seed']}")
            n_pass += passed
        mean = float(np.mean([float(row['pad_hold_sec']) for row in rows]))
        summary = summaries[condition,name]
        if int(summary['successes']) != n_pass or int(summary['count']) != len(rows) or not np.isclose(mean,float(summary['mean_hold'])):
            raise ValueError(f'Historical panel disagrees at {condition}/{name}')
        panels.setdefault(condition,{})[name] = dict(successes=n_pass,episodes=len(rows),mean_hold_sec=mean)
    return cpu_anchors(task), panels
