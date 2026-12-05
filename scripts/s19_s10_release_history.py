"""Audit the released S10 physical rows and the original CPU test-case fingerprints."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT/'artifacts/orca_benchmark_suite/S19/S10/heldout_curves/ppo_s22101/aligned/step_000000000.json'
CASE_FILE_SHA = 'ee63b652dfe5f25d540426eb45b5f398ab105e5900d7b4f13ea1e42a64ae8a86'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprints(seeds):
    if digest(CASES) != CASE_FILE_SHA:
        raise ValueError('Published December 4 S10 CPU anchor changed')
    record = json.loads(CASES.read_bytes())
    if record['protocol']['seeds'] != seeds or record['protocol']['evaluation_backend'] != 'cpu':
        raise ValueError('S10 test-case identities differ from the published anchor')
    return record['initial_qpos_sha256']


def published_history(plan):
    from report_s19_pose import STEPS, verify_episodes
    suite = ROOT/'artifacts/orca_benchmark_suite'
    archive = suite/'S10'
    manifest = ROOT/'release/developer_manifest.json'
    reset_evidence = json.loads((ROOT/'docs/experiments/S19/新机三组初态核验_20261206.json').read_bytes())
    if digest(manifest) != reset_evidence['release_manifest_sha256']:
        raise ValueError('Legacy release manifest changed')
    files = json.loads(manifest.read_bytes())['files']
    def checked(path):
        if digest(path) != files[str(path.relative_to(ROOT))]['sha256']:
            raise ValueError(f'Historical file differs: {path}')
        return path
    checked(archive/'protocol.json')
    for name, expected in plan['hashes'].items():
        if digest(ROOT/name) != expected:
            raise ValueError(f'Original S10 input changed: {name}')
    start,count = plan['test']
    seeds = list(range(start,start+count))
    ids = fingerprints(seeds)
    source = suite/'S19/S10/heldout_curves'
    previous = sorted(source.glob('*/aligned/step_*.json'))
    if len(previous) != 20:
        raise ValueError('Missing a December 4 CPU verification panel')
    for path in previous:
        rec = json.loads(path.read_bytes())
        if rec['initial_qpos_sha256'] != ids or rec['protocol']['seeds'] != seeds:
            raise ValueError(f'Historical CPU case IDs differ: {path}')
    verified = json.loads(checked(archive/'report/completion_audit.json').read_bytes())
    groups = defaultdict(list)
    with checked(archive/'report/episodes.csv').open() as stream:
        for row in csv.DictReader(stream):
            label = row['method']
            name = ('reference_exact_quality_s0' if label == 'reference_exact'
                    else f"{label}_s{row['training_seed']}")
            cleaned = {}
            for key in ('success30','final_valid','forbidden','full_path_success30'):
                if row[key] not in ('True','False'):
                    raise ValueError(f'Invalid flag in {name}: {key}')
                cleaned[key] = row[key] == 'True'
            for key in ('hold_sec','initial_penetration_m','max_released_penetration_m','released_rope_force_n','max_path_penetration_m'):
                cleaned[key] = float(row[key])
            cleaned['seed'] = int(row['seed'])
            groups[name].append(cleaned)
    results, training = {}, {}
    for group in verified['evaluations']:
        name = Path(group['run']).name
        rows = groups.pop(name)
        verify_episodes(rows,seeds)
        config = json.loads(checked(ROOT/group['run']/'run_config.json').read_bytes())
        summary = json.loads(checked(ROOT/group['run']/'summary.json').read_bytes())
        successes = sum(row['success30'] for row in rows)
        if (config['backend'] != 'gpu' or config['eval_start'] != start or config['eval_count'] != count
                or successes != group['successes'] or len(rows) != group['count']
                or successes/count != summary['rows'][-1]['success30']):
            raise ValueError(f'Historical GPU scoring disagrees: {name}')
        if config['checkpoint'] and digest(checked(Path(config['checkpoint']))) != config['checkpoint_sha256']:
            raise ValueError(f'Historical evaluation weight differs: {name}')
        results[name] = dict(successes=successes,cases=count,full_path_successes=sum(r['full_path_success30'] for r in rows))
    if groups or sum(r['cases'] for r in results.values()) != verified['unique_policy_state_evaluations']:
        raise ValueError('Released physical cases do not cover the historical audit')
    for relative in verified['training_runs']:
        run = ROOT/relative
        summary = json.loads(checked(run/'summary.json').read_bytes())
        end = checked(run/f'step_{STEPS[-1]:09d}/params.pkl')
        with checked(run/'metrics.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        if [int(r['step']) for r in rows] != list(STEPS) or summary['final_step'] != STEPS[-1]:
            raise ValueError(f'Historical development grid changed: {run}')
        training[run.name] = dict(final_sha256=digest(end),development_rates=[float(r['success30']) for r in rows])
    return dict(train=training,test={'aligned':results},cpu_anchor_sha256=CASE_FILE_SHA,
                source='Published physical cases, final weights, development metrics and December 4 CPU reset fingerprints. Historical intermediate GPU weights and development case records were not re-audited.')

def replay_starts(destination):
    """Export all 128 S10 resets on the selected historical backend."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from run_s10_job import OrcaS10Grasp

    suite = ROOT/'artifacts/orca_benchmark_suite'
    config = json.loads((suite/'S10/eval/reference_s0/run_config.json').read_bytes())
    model, selection = suite/'S10/inputs/model.xml', Path(config['selection'])
    if digest(model) != config['model_sha256'] or digest(selection) != config['selection_sha256']:
        raise ValueError('The historical S10 scene or selection differs')
    jax.config.update('jax_pmap_shmap_merge',False)
    jax.config.update('jax_default_matmul_precision','highest')
    env = OrcaS10Grasp(model,json.loads(selection.read_bytes()),'pure')

    @jax.jit
    def reset(ids):
        keys = jax.vmap(jax.random.PRNGKey)(ids)
        return jax.vmap(lambda key: env.reset(key).data.qpos)(keys)

    batch = config['eval_batch']
    seeds = np.arange(config['eval_start'],config['eval_start']+config['eval_count'])
    qpos = np.concatenate([np.asarray(reset(jnp.asarray(seeds[i:i+batch],jnp.int32)))
                           for i in range(0,len(seeds),batch)])
    if qpos.shape != (128,31) or not np.isfinite(qpos).all():
        raise ValueError('S10 reset records have the wrong shape or values')
    if jax.default_backend() == 'cpu' and [hashlib.sha256(row.tobytes()).hexdigest() for row in qpos] != fingerprints(seeds.tolist()):
        raise ValueError('Replayed CPU states differ from the published test-case fingerprints')
    destination.mkdir(exist_ok=True,parents=True)
    path = destination/(jax.default_backend()+'.npz')
    if path.exists():
        with np.load(path,allow_pickle=False) as old:
            np.testing.assert_array_equal(old['seeds'],seeds)
            np.testing.assert_array_equal(old['qpos'],qpos)
    else:
        np.savez_compressed(path,qpos=qpos,seeds=seeds)
    print(jax.default_backend(),len(seeds),digest(path))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-resets',type=Path,required=True,metavar='DIRECTORY')
    replay_starts(parser.parse_args().replay_resets)
