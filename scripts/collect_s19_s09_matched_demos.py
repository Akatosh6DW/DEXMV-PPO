"""Collect original and R1 S09 teachers on the same frozen historical resets."""

from argparse import ArgumentParser
from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from collect_s19_s09_reference_starts import FIT, SUITE, load_delta
from report_s19_pose import verify_episodes
import run_s09_job as runner
from run_s19_guidance_history import digest, read, save
from s19_ppo_resume import instrument


OUTPUT = SUITE/'S19/S09/paired_demonstrations'
SOURCE = SUITE/'S09/demonstrations'
MODEL = SUITE/'S09/inputs/model.xml'
REFERENCE = MODEL.with_name('reference.npz')
ARMS = ('original','recovery')
FIELDS = ('obs','action','active')


def atomic_npz(path, values):
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **values)
    temporary.replace(path)


def recipe():
    original = read(SOURCE/'dataset_manifest.json')
    config = read(SOURCE/'run_config.json')
    seeds = original['attempted_seeds']
    if (original['dataset_sha256'] != digest(SOURCE/'trajectories.npz')
            or original['model_sha256'] != digest(MODEL) or original['reference_sha256'] != digest(REFERENCE)
            or config['method'] != 'collect' or config['orientation'] != 'uniform' or config['steps']
            or seeds != list(range(config['eval_start'],config['eval_start']+config['eval_count']))
            or config['eval_count']%config['eval_batch']):
        raise ValueError('The archived S09 teacher recipe has changed')
    count = original.get('train_episodes',len(original['seeds'])*3//4)
    return config, dict(attempted_seeds=seeds, original_train_seeds=original['seeds'][:count],
                        original_validation_seeds=original['seeds'][count:], batch=config['eval_batch'],
                        original_dataset_sha256=original['dataset_sha256'],
                        original_manifest_sha256=digest(SOURCE/'dataset_manifest.json'),
                        expect_cpu_replay=True, fit_sha256=digest(FIT),
                        wrapper_sha256=digest(Path(__file__)), model_sha256=digest(MODEL),
                        reference_sha256=digest(REFERENCE))


def evaluate(rollout, weights, controls, arm, ids, output):
    folder = output/arm/f'batch_{ids[0]}'
    folder.mkdir(parents=True,exist_ok=True)
    report, archive = folder/'episodes.json', folder/'accepted.npz'
    if not report.is_file():
        initial, trace = jax.device_get(rollout(weights,jp.asarray(ids,jp.int32),controls))
        if not np.isfinite(initial).all() or not all(np.isfinite(value).all() for value in trace.values()):
            raise ValueError(f'Nonfinite teacher episode under {arm}')
        _, episodes = runner.summarize(trace,ids)
        accepted = np.asarray([case['success30'] for case in episodes],dtype=bool)
        values = {name:trace[name][accepted] for name in FIELDS}
        values.update(qpos=initial,seeds=np.asarray(ids)[accepted])
        atomic_npz(archive,values)
        save(report,dict(arm=arm,seeds=ids,archive_sha256=digest(archive),episodes=episodes))
    result = read(report)
    if result['arm'] != arm or result['seeds'] != ids or result['archive_sha256'] != digest(archive):
        raise ValueError(f'Teacher batch evidence differs at {folder}')
    verify_episodes(result['episodes'],ids)
    with np.load(archive,allow_pickle=False) as arrays:
        accepted = [case['seed'] for case in result['episodes'] if case['success30']]
        np.testing.assert_array_equal(arrays['seeds'],accepted)
        if arrays['obs'].shape != (len(accepted),800,123) or arrays['action'].shape != (len(accepted),800,17):
            raise ValueError(f'Teacher evidence has the wrong policy interface: {folder}')
    print(arm,ids[0],len(accepted),'/',len(ids),flush=True)
    return dict(archive=archive,episodes=result['episodes'])


def export(results, protocol, output):
    traces, successful, active_steps = {}, {}, {}
    for arm, batches in results.items():
        rows = {}
        for batch in batches.values():
            with np.load(batch['archive'],allow_pickle=False) as values:
                for i, seed in enumerate(values['seeds']):
                    rows[int(seed)] = {key:values[key][i] for key in FIELDS}
        traces[arm] = rows
        successful[arm] = sorted(rows)
        active_steps[arm] = round(20*sum(row['duration_sec'] for record in batches.values() for row in record['episodes']))
    common = set(traces['original']) & set(traces['recovery'])
    train = [seed for seed in protocol['original_train_seeds'] if seed in common]
    validation = [seed for seed in protocol['original_validation_seeds'] if seed in common]
    ready = len(train)>=2 and len(validation)>=1 and len(train)+len(validation)>=4
    report = dict(complete=True, ready_for_bc=ready, successful_seeds=successful,
                  training=train, validation=validation, active_control_steps=active_steps)
    if not ready:
        save(output/'coverage.json',report)
        print('Completed physical teacher comparison; too few shared successful episodes for matched BC.',flush=True)
        return
    exported = {}
    for arm in ARMS:
        folder = output/'matched'/arm
        folder.mkdir(parents=True,exist_ok=True)
        archive = folder/'trajectories.npz'
        ids = train+validation
        values = {key:np.stack([traces[arm][seed][key] for seed in ids]) for key in FIELDS}
        if archive.is_file():
            with np.load(archive,allow_pickle=False) as existing:
                for key,value in values.items():
                    np.testing.assert_array_equal(existing[key],value)
        else:
            atomic_npz(archive,values)
        save(folder/'dataset_manifest.json',dict(seeds=ids, train_episodes=len(train), actor_dim=123,
             physics_backend=runner.OrcaS09Grasp.physics_backend, model_sha256=protocol['model_sha256'],
             reference_sha256=protocol['reference_sha256'], dataset_sha256=digest(archive),
             teacher=arm, mapping_fit_sha256=protocol['fit_sha256'], number_of_original_test_resets_used=0),freeze=True)
        exported[arm] = digest(archive)
    save(output/'coverage.json',dict(report, matched_dataset_sha256=exported),freeze=True)
    print('Matched teacher split:',len(train),len(validation),flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--limit-batches',type=int,help='Physically replay a prefix with the full protocol locked')
    args = parser.parse_args()
    if jax.default_backend() != 'cpu' or (args.limit_batches is not None and args.limit_batches<1):
        parser.error('Use CPU and a positive optional batch count')
    config, protocol = recipe()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    save(OUTPUT/'protocol.json',protocol,freeze=True)
    batches = [protocol['attempted_seeds'][i:i+protocol['batch']]
               for i in range(0,len(protocol['attempted_seeds']),protocol['batch'])]
    selected = batches[:args.limit_batches]
    env = runner.OrcaS09Grasp(MODEL,'pure',REFERENCE,
                              approach_weight=config['approach_weight'],coverage_weight=config['coverage_weight'])
    net, weights = runner.initialize_matched(env,0,.1)
    factory, _ = instrument(runner.evaluator, (
        ('def evaluate(params, seeds):', 'def evaluate(params, seeds, controls):'),
        ('env.ctrl_to_action(env.reference_base(state.info))',
         'env.ctrl_to_action(controls[state.info["reference_index"],jp.minimum(state.info["step"],799)])'),
    ))
    rollout = factory(env,net,reference=True)
    controls = {arm:env.reference_ctrl+load_delta(FIT,arm)[0] for arm in ARMS}
    results = {arm:{} for arm in ARMS}
    for batch in selected:
        for arm in ARMS:
            results[arm][batch[0]] = evaluate(rollout,weights,controls[arm],arm,batch,OUTPUT)
        files = [results[arm][batch[0]]['archive'] for arm in ARMS]
        with np.load(files[0],allow_pickle=False) as original, np.load(files[1],allow_pickle=False) as recovery:
            np.testing.assert_array_equal(original['qpos'],recovery['qpos'])
    if selected == batches:
        export(results,protocol,OUTPUT)


if __name__ == '__main__':
    main()
