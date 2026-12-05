"""Run the preregistered single-template S09 intervention on fresh uniform resets."""
from argparse import ArgumentParser, Namespace
from io import BytesIO
from hashlib import sha256
from pathlib import Path

import numpy as np

from evaluate_s19_pose import ROOT, digest, evaluate
from s19_handoff_provenance import freeze_sources
from report_s19_cube import convergence
from report_s19_pose import STEPS, verify_episodes
from run_s09_study import check_protocol, jobs
from run_s19_pose_matrix import audit_mapping, freeze, load, run_directory, script, training_evidence


OUT = ROOT / 'S19/new_20261206/s09_template3'
SOURCE = ROOT / 'S19/S09/map_R1/fit.json'
FORMAL = ROOT / 'S19/S09/formal'
TEST = list(range(2742000, 2742128))
SEEDS = (9101, 9102, 9103)


def prepare():
    if digest(SOURCE) != 'a6a38a1a8ab2244ffe8acb394b2c9d74c9276a4869a99fd91c661565a8774eb8':
        raise ValueError('S09 source fit differs from preregistration')
    original = load(SOURCE)
    controls = {}
    for name in ('original', 'nominal', 'recovery'):
        path = SOURCE.with_name(f'{name}_reference.npz')
        if digest(path) != original['methods'][name]['sha256']:
            raise ValueError(f'S09 archive changed for {name}')
        with np.load(path, allow_pickle=False) as data:
            controls[name] = data['ctrl']
            np.testing.assert_array_equal(data['candidate_ids'], original['methods'][name]['candidate_ids'])
    np.testing.assert_array_equal(controls['recovery'][3], controls['nominal'][3])
    ctrl = controls['original'].copy()
    ctrl[3] = controls['recovery'][3]
    changed = [i for i in range(len(ctrl)) if not np.array_equal(ctrl[i], controls['original'][i])]
    if len(ctrl) != 6 or changed != [3]:
        raise ValueError(f'Unexpected changed templates {changed}')
    ids = np.array(original['methods']['original']['candidate_ids'])
    ids[3] = original['methods']['recovery']['candidate_ids'][3]
    buf = BytesIO()
    np.savez_compressed(buf, ctrl=ctrl, candidate_ids=ids)
    folder = OUT / 'mapping'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'recovery_reference.npz'
    if not path.exists():
        temp = path.with_suffix('.partial')
        temp.write_bytes(buf.getvalue())
        temp.replace(path)
    if path.read_bytes() != buf.getvalue():
        raise ValueError('Existing single-template control bank differs')
    fit = folder / 'fit.json'
    freeze(fit, dict(task='S09', source_sha256=original['source_sha256'], model_sha256=original['model_sha256'],
                     parent_fit_sha256=digest(SOURCE), changed_template_indices=changed,
                     methods={'recovery':{'sha256':digest(path),'candidate_ids':ids.tolist()}},
                     template_sha256=[sha256(frame.tobytes()).hexdigest() for frame in ctrl]))
    return fit


def policies(seed, fit, protocol):
    control = run_directory('S09', FORMAL, seed, 'original', SEEDS[0])
    source, argv, budget = next((path, cmd, n) for path, cmd, n in jobs('train', protocol)
                                if path.name == f'residual_s{seed}')
    cfg = load(source / 'run_config.json')
    dev = protocol['development_seeds']
    if budget != STEPS[-1] or float(cfg['learning_rate']) != .0003:
        raise ValueError('Unexpected S09 residual PPO recipe')
    control_record = training_evidence(control, cfg, dev, cpu=True)
    audit_mapping('S09', control, 'original')
    freeze(OUT / 'bindings' / f'original_s{seed}.json', control_record)
    run = OUT / 'train' / f'template3_s{seed}'
    if not (run / 'summary.json').is_file():
        run.parent.mkdir(exist_ok=True)
        command = argv[2:]
        command[command.index('--output')+1] = str(run)
        resume = ('--resume',) if (run/'s19_resume.json').is_file() else ()
        script('train_s19_pose.py','--task','S09','--fit',fit,*resume,*command,'--allow-cpu',
               log=run.with_suffix('.log'))
    record = training_evidence(run, cfg, dev, cpu=True)
    mapping = load(run/'s19_mapping.json')
    if mapping['fit_sha256'] != digest(fit) or mapping['mapped_reference_sha256'] != digest(fit.with_name('recovery_reference.npz')):
        raise ValueError('Single-template PPO loaded the wrong reference')
    freeze(OUT / 'bindings' / f'template3_s{seed}.json', record)
    return {'original':control, 'template3':run}


def compare(runs, reset):
    results = {}
    grid = np.asarray(STEPS)
    for seed, arms in runs.items():
        panels = {}
        curves = {}
        for arm, run in arms.items():
            panels[arm] = {}
            for step in STEPS:
                path = OUT/'heldout'/run.name/'uniform'/f'step_{step:09d}.json'
                data = load(path)
                verify_episodes(data['episodes'], TEST)
                binding = data['protocol']
                if (binding['checkpoint_sha256'] != digest(run/f'step_{step:09d}/params.pkl')
                        or binding['training_backend'] != 'cpu' or binding['evaluation_backend'] != 'cpu'
                        or binding['mapped_reference_sha256'] != (None if arm == 'original' else
                            load(run/'s19_mapping.json')['mapped_reference_sha256'])):
                    raise ValueError(f'Checkpoint or reference mismatch: {path}')
                signature = (data['initial_qpos_sha256'], [row['selected_reference'] for row in data['episodes']])
                if reset and reset[0] != signature:
                    raise ValueError(f'Initial states or template routing changed at {path}')
                if not reset:
                    reset.append(signature)
                panels[arm][step] = np.asarray([row['success30'] for row in data['episodes']], dtype=int)
            rates = np.asarray([v.mean() for v in panels[arm].values()])
            curves[arm] = dict(formal_success_by_step=rates.tolist(), threshold=convergence(grid,rates,.75),
                               normalized_auc=float(np.trapezoid(rates,grid)/grid[-1]),
                               zero_adjusted_auc=float(np.trapezoid(rates-rates[0],grid)/grid[-1]))
        strata = {}
        index = np.asarray(reset[0][1])
        for key in ['all',*range(6)]:
            mask = np.ones(len(TEST),dtype=bool) if key=='all' else index == key
            baseline = panels['original'][STEPS[-1]][mask]
            treated = panels['template3'][STEPS[-1]][mask]
            strata[str(key)] = dict(cases=int(mask.sum()),original=int(baseline.sum()),treated=int(treated.sum()),
                                    gained=int(((baseline==0)&(treated==1)).sum()),
                                    lost=int(((baseline==1)&(treated==0)).sum()),
                                    paired_difference=float((treated-baseline).mean()) if mask.any() else None)
        results[seed] = dict(curves=curves,final_by_template=strata)
    primary = {seed:results[seed]['final_by_template']['3']['paired_difference'] for seed in runs}
    mean_effect = float(np.mean(list(primary.values()))) if all(v is not None for v in primary.values()) else None
    return dict(training_seeds=SEEDS,test_seeds=TEST,steps=STEPS,primary_subset_index=3,
                primary_paired_difference_by_training_seed=primary, primary_mean_training_seed_difference=mean_effect,
                results=results,reset_fingerprints=reset[0][0],template_indices=reset[0][1])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    protocol = check_protocol()
    fit = prepare()
    if args.prepare_only:
        print('Prepared and verified the six deployed control arrays:',digest(fit),flush=True)
        return
    freeze_sources(OUT, ('run_s19_s09_template3.py', 'run_s19_pose_matrix.py', 'train_s19_pose.py',
                         'evaluate_s19_pose.py', 'orca_s09_env.py', 'report_s19_pose.py', 'report_s19_cube.py'))
    runs = {seed:policies(seed,fit,protocol) for seed in SEEDS}
    args = Namespace(task='S09',steps=list(STEPS),verify_archived_resets=False,reference_only=False,
                     full_path_audit=False,output=OUT/'heldout')
    for arms in runs.values():
        for run in arms.values():
            evaluate(args,run,run.name,'uniform',TEST[0],len(TEST))
    freeze(OUT/'report.json', compare(runs,[]))


if __name__ == '__main__':
    main()
