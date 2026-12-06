"""Run the S05/S06 paired histories whose original inputs and published S19 recipes survive."""
from argparse import ArgumentParser
from pathlib import Path
from subprocess import CalledProcessError

from run_s19_pad_history import ROOT, SUITE, digest, read, rerun, save
from restore_s19_pad_sources import published


SOURCES = {
    'S05': {'archive.json': ('T07_pad_residual', 'T01_residual_probe', 'T02_residual_std03',
                             'T03_source_up_residual', 'T04_height_feedback'), 'guided_archive.json': ('T09_pad_guided',),
            'additional_guided_archive.json': ('T10_pad_guided_long',)},
    'S06': {'archive.json': ('T08_residual_implicit', 'T03_residual_solver', 'T05_residual_lr3e5'),
            'guided_archive.json': ('T09_guided_implicit','T11_guided_bc20k',
                                    'T12_guided_lr1e5','T13_guided_std01')},
}
EARLY_RECIPES = {
    'S05': {'T01_residual_probe': 'P09_long_refinement', 'T02_residual_std03': 'P09_long_refinement',
            'T03_source_up_residual': 'P12_refinement_bound40', 'T04_height_feedback': 'P12_refinement_bound40'},
    'S06': {'T03_residual_solver': 'P06_probe_retry', 'T05_residual_lr3e5': 'P06_probe_retry'},
}
PUBLISHED_HASHES = {
    "release/developer_manifest.json": "99b639c768b554ef075adc654d9664dd697e1d1e1825ff8aeca4cb7f6ec71016",
    "artifacts/orca_benchmark_suite/S19/S05/map_R1/fit.json": "6a6e7bec47291193bf0045d3c4474c7569fdc3339b8a4e9a078a20a91b46baeb",
    "artifacts/orca_benchmark_suite/S19/S05/development_history/archive.json": "7c122e31fbc0bf88843bffcae2e7cb650e1b4315306fec14586163c11fccfbfa",
    "artifacts/orca_benchmark_suite/S19/S05/development_history/guided_archive.json": "ece5034df17e370099461c797d33e21594ac8d6f0ba60f3c70a8dfd9696fc87a",
    "artifacts/orca_benchmark_suite/S19/S05/development_history/additional_guided_archive.json": "5894ed1f2e34a89ec3f817179942a8f15b14f4d959b57ed0c4b1ec0f3c7e21dc",
    "artifacts/orca_benchmark_suite/S19/S06/map_R1/fit.json": "f9da445d52800887cb4646cff60dcdef3d39b12cdcb7472191c42be2329215ca",
    "artifacts/orca_benchmark_suite/S19/S06/development_history/archive.json": "80b6458b1b76607c4b703f04d41819fa5f3252e4f069aaf847e7e832ab375ad0",
    "artifacts/orca_benchmark_suite/S19/S06/development_history/guided_archive.json": "636363e80970cf1bc33f4f5ea77cd0113b7a7cb3907b5aab8d9a63639119e63a"
}


def checked(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f'Published input differs at {path}')
    return actual


def recoverable(task, released):
    output = SUITE/'S19'/task
    history = output/'development_history'
    fitted = output/'map_R1/fit.json'
    checked(fitted, PUBLISHED_HASHES[str(fitted.relative_to(ROOT))])
    fit = read(fitted)
    mapped = fitted.with_name('recovery_reference.npz')
    checked(mapped, fit['methods']['recovery']['ref_sha256'])
    early = published(task, 'early_reference_replay' if task == 'S05' else 'solver_reference_replay')
    entries = {}
    for name, experiments in SOURCES[task].items():
        archive = history/name
        archive_hash = checked(archive, PUBLISHED_HASHES[str(archive.relative_to(ROOT))])
        settings = read(archive)
        for label in experiments:
            row = settings[label]
            model, reference = Path(row['model']), Path(row['reference'])
            if label in EARLY_RECIPES[task]:
                case = early['cases'][EARLY_RECIPES[task][label]]
                if (str(model), str(reference)) != (case['model'], case['source']):
                    raise ValueError(f'Archived case and recipe disagree at {label}')
                inputs = dict(model=checked(model, case['model_sha256']),
                              reference=checked(reference, case.get('source_sha256', fit['source_sha256'])))
                if task == 'S05':
                    from hashlib import sha256
                    key = sha256(f"{inputs['model']}:{inputs['reference']}".encode()).hexdigest()
                    original_fit = history/'mapping'/key/'fit/fit.json'
                    prior = read(original_fit)
                    if (prior['task'], prior['model_sha256'], prior['source_sha256']) != (task, inputs['model'], inputs['reference']):
                        raise ValueError(f'Historical R1 fit differs at {original_fit}')
                    inputs['fit_sha256'] = digest(original_fit)
                    inputs['mapped_reference'] = checked(original_fit.with_name('recovery_reference.npz'),
                                                         prior['methods']['recovery']['ref_sha256'])
            else:
                inputs = dict(model=checked(model,fit['model_sha256']), reference=checked(reference,fit['source_sha256']),
                              mapped_reference=digest(mapped), fit_sha256=digest(fitted))
            config = SUITE/task/label/'run_config.json'
            if config.is_file():
                inputs['retained_original_config'] = checked(config,row['archive_config_sha256'])
            if 'source_dataset' in row:
                teacher = Path(row['source_dataset'])
                manifest = teacher.parent/'dataset_manifest.json'
                collection = teacher.parent/'run_config.json'
                for file in (teacher, manifest, collection):
                    meta = released[str(file.relative_to(ROOT))]
                    inputs[file.name] = checked(file,meta['sha256'])
                cfg, desc = read(collection), read(manifest)
                if (desc['dataset_sha256'] != inputs[teacher.name] or cfg['method'] != 'collect' or cfg['steps'] != 0
                        or any(packet['model_sha256'] != inputs['model'] or packet['reference_sha256'] != inputs['reference']
                               for packet in (cfg,desc))):
                    raise ValueError(f'Teacher collection differs for {task}/{label}')
            entries[label] = (row,dict(archive_sha256=archive_hash, inputs=inputs))
    return entries


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs', action='store_true')
    parser.add_argument('--task', choices=tuple(SOURCES))
    parser.add_argument('--recipe', action='append', help='Run a selected registered recipe from --task. May be repeated.')
    parser.add_argument('--minimum-memory-kib', type=int, default=6000000)
    args = parser.parse_args()
    if args.recipe and (not args.task or set(args.recipe).difference(
            name for group in SOURCES[args.task].values() for name in group)):
        parser.error('--recipe requires a matching registered --task and recipe name')
    if args.minimum_memory_kib < 1:
        parser.error('A positive memory threshold is required')
    release = ROOT/'release/developer_manifest.json'
    checked(release,PUBLISHED_HASHES[str(release.relative_to(ROOT))])
    released = read(release)['files']
    failures = []
    for task in ([args.task] if args.task else SOURCES):
        entries = recoverable(task,released)
        output = SUITE/'S19'/task/'development_history'
        for name,(record,bindings) in entries.items():
            if args.recipe and name not in args.recipe:
                continue
            print(task,name,'verified published recipe and native inputs',flush=True)
            if args.check_inputs:
                continue
            try:
                folder = output/'handoff_reruns'/name if name in EARLY_RECIPES[task] else output/name
                result = rerun(task,folder,record,args.minimum_memory_kib)
                save(folder/'comparison_handoff.json',dict(comparison=result,bindings=bindings,
                     historical_source='Frozen S19 recipe and historical development counts',
                     scope='Paired CPU training and development. Independent E01 and historical raw-episode audits are separate.'),
                     freeze=True)
                if result['status'] not in ('completed','verified_physics_stop'):
                    failures.append((task,name,result['status']))
                print(task,name,result['status'],flush=True)
            except (OSError, ValueError, RuntimeError, CalledProcessError) as error:
                failures.append((task,name,str(error)))
                print('INCOMPLETE',task,name,error,flush=True)
    if failures:
        raise RuntimeError(f'Unfinished paired training histories: {failures}')


if __name__ == '__main__':
    main()
