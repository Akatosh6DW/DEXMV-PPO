"""Re-run the S05 and S06 PPO recipes with paired video references."""

from argparse import ArgumentParser
import csv
from fcntl import LOCK_EX, flock
from hashlib import sha256
from os import environ
from pathlib import Path
import subprocess
import sys
from time import time_ns

import numpy as np

from collect_s19_pad_demos import ARRAYS, BATCH, load_collection
from report_s19_cube import convergence, paired
from run_s19_early_cube import wait_for_memory
from run_s19_guidance_history import digest, read, save


ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT/'artifacts/orca_benchmark_suite'
MODES = ('original', 'recovery')
SETTINGS = ('seed', 'steps', 'eval_count', 'eval_start', 'std', 'learning_rate', 'pad_shaping')
ARCHIVE_CONVERGENCE_FIELDS = ('first', 'last', 'max', 'best_step', 'first_confirmed_step', 'n_checkpoints', 'auc')
S06_NUMERICAL_GUARD_MAPPINGS = {
    '4092bdad65e1149d57b6bcb8ce88fd62f3aed4e79af6f9749d5f5b00fa502f30',  # P01_probe early reference
    'eb37f109ad2ae38e1641c9b464942ce7579f15b479ac576fb78824b0cb396b07',  # P02_probe early reference
    '96b2a2b3de0e1bdb38e125805d1cada639e7925a60a2567f3075c9ae6017d936',  # P04_probe early reference
    '4ea70ccfe801f14f437b9c150a2e554c16b1909d471ca8cff43e206aaca1f072',  # P03 refinement
    'd0b37a1d4f12ead576ed4c87b4a789f8f335d5d144ce5f12a9fad3db327e6cc3',  # P06 solver
}
STUDIES = {
    'S05': (40960, ('T01_residual_probe', 'T02_residual_std03', 'T03_source_up_residual',
                   'T04_height_feedback', 'T05_original_mount_residual', 'T06_learning_rate',
                   'T07_pad_residual')),
    'S06': (20480, ('T02_residual_probe_retry', 'T03_residual_solver', 'T05_residual_lr3e5',
                   'T08_residual_implicit')),
}
GUIDED_RUNS = {
    'S05': ('T09_pad_guided',),
    'S06': ('T09_guided_implicit', 'T11_guided_bc20k', 'T12_guided_lr1e5', 'T13_guided_std01'),
}
ADDITIONAL_RUNS = {
    ('S05', 'guided'): {'T10_pad_guided_long': (163840, 5, None)},
    ('S06', 'residual'): {'T07_residual_dt25': (20480, 3, 0)},
    ('S06', 'guided'): {
        'T04_guided_probe': (20480, 3, 10240),
        'T06_guided_std03': (20480, 3, 10240),
    },
}
PHYSICS_ERRORS = (
    'FloatingPointError: MuJoCo warned about invalid physics or silently reset the simulation',
    'FloatingPointError: Nonfinite native physics',
)
SELECTED_GUIDED = {'S05': 'T10_pad_guided_long', 'S06': 'T12_guided_lr1e5'}


def checked_curve(folder, config, *, through=None):
    with (folder/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    interval = config['checkpoint_interval']
    horizon = config['steps'] if through is None else through
    if not 0 <= horizon <= config['steps'] or horizon % interval:
        raise ValueError(f'Unexpected checkpoint boundary at {folder}')
    steps = list(range(0, horizon+1, interval))
    if [int(row['step']) for row in rows] != steps:
        raise ValueError(f'Unexpected checkpoints at {folder}')
    scores, initial = [], None
    cases = list(range(config['eval_start'], config['eval_start']+config['eval_count']))
    for step, row in zip(steps, rows, strict=True):
        checkpoint = folder/f'step_{step:09d}'
        if not (checkpoint/'params.pkl').is_file():
            raise ValueError(f'Missing policy checkpoint at {checkpoint}')
        episodes = read(checkpoint/'episodes.json')
        if ([episode['seed'] for episode in episodes] != cases
                or any(type(episode['success30']) is not bool for episode in episodes)):
            raise ValueError(f'Unexpected initial seeds or scoring at {checkpoint}')
        flags = [int(episode['success30']) for episode in episodes]
        if not np.isclose(np.mean(flags), float(row['success30'])):
            raise ValueError(f'Case outcomes disagree with the curve at {checkpoint}')
        scores.append(flags)
        path = checkpoint/'initial_states.npz'
        with np.load(path, allow_pickle=False) as packet:
            np.testing.assert_array_equal(packet['seeds'], cases)
            qpos = packet['qpos']
            if len(qpos) != len(cases) or not np.isfinite(qpos).all():
                raise ValueError(f'Invalid initial states at {path}')
        if initial is not None:
            np.testing.assert_array_equal(initial, qpos)
        initial = qpos
    values = np.array(scores)
    stats = convergence(np.asarray(steps), values.mean(axis=1), .75) if len(steps) > 1 else None
    return dict(steps=steps, counts=values.sum(axis=1).tolist(), episodes=len(values[0]),
                convergence=stats), initial


def archive_recipes(task, method='residual', *, additional=False):
    steps, names = STUDIES[task]
    if method == 'guided':
        names = GUIDED_RUNS[task]
    result = {}
    selected = ADDITIONAL_RUNS.get((task, method), {}) if additional else {
        name: (steps, 3, None) for name in names}
    for name, (budget, evaluations, through) in selected.items():
        folder = SUITE/task/name
        path = folder/'run_config.json'
        config = read(path)
        summary_path = folder/'summary.json'
        if through is None:
            summary = read(summary_path)
            if summary['status'] != 'completed' or summary['final_step'] != budget:
                raise ValueError(f'Archived training was not completed at {folder}')
        elif summary_path.is_file():
            raise ValueError(f'Archived interrupted run now has a completion record at {folder}')
        model, reference = (Path(config[key]) for key in ('model', 'reference'))
        if (config['method'] != method or bool(config['dataset']) != (method == 'guided')
                or config['checkpoint'] is not None
                or (config['steps'], config['evals']) != (budget, evaluations)
                or (digest(model), digest(reference)) != (config['model_sha256'], config['reference_sha256'])):
            raise ValueError(f'Invalid archived training recipe at {folder}')
        for filename, expected in config['source_sha256'].items():
            if digest(folder/'sources'/filename) != expected:
                raise ValueError(f'Archived source changed at {folder}/{filename}')
        recipe = {key: config[key] for key in SETTINGS}
        recipe.update(height_weight=config.get('height_weight', 0.), checkpoint_interval=budget//(evaluations-1))
        curve, _ = checked_curve(folder, recipe, through=through)
        # Keep the original archive schema while the new curves retain the extra threshold metrics.
        if curve['convergence'] is not None:
            curve['convergence'] = {field: curve['convergence'][field] for field in ARCHIVE_CONVERGENCE_FIELDS}
        result[name] = dict(archive_config_sha256=digest(path), recipe=recipe, archival_curve=curve,
                            model=str(model), reference=str(reference))
        if through is not None:
            result[name]['archival_stop'] = dict(last_committed_step=through, reason='invalid_native_physics',
                source_log_sha256=digest(ROOT/'docs/experiments/S06/iteration_log.md'))
        if method == 'guided':
            teacher = Path(config['dataset'])
            manifest = read(teacher.parent/'dataset_manifest.json')
            collection = read(teacher.parent/'run_config.json')
            if (manifest['dataset_sha256'] != digest(teacher)
                    or config['dataset_sha256'] != manifest['dataset_sha256']
                    or collection['method'] != 'collect' or collection['steps'] != 0
                    or manifest['model_sha256'] != config['model_sha256']
                    or manifest['reference_sha256'] != config['reference_sha256']
                    or collection['model_sha256'] != config['model_sha256']
                    or collection['reference_sha256'] != config['reference_sha256']):
                raise ValueError(f'Archived guided recipe has different demonstrations at {folder}')
            recipe['bc_updates'] = config['bc_updates']
            result[name]['source_dataset'] = str(teacher)
    return result


def run(script, *options, python=None):
    subprocess.run([python or sys.executable, '-u', ROOT/'scripts'/script, *map(str, options)], cwd=ROOT, check=True)


def label_options(protocol):
    seeds = protocol['seeds']
    if not seeds or seeds != list(range(seeds[0], seeds[0]+len(seeds))):
        raise ValueError('The archived mapping needs a contiguous population of initial states')
    options = ['--benchmarks', *protocol['benchmarks'], '--seed-start', seeds[0], '--count', len(seeds),
               '--force', *protocol['force_n'], '--candidates', *protocol['candidate_ids']]
    if protocol['vertical']:
        options.append('--vertical')
    if protocol['matched_drift_mm'] is not None:
        options.extend(('--matched-drift-mm', protocol['matched_drift_mm']))
    return options


def prepare_labels(task, model, source, path, template, minimum, *, split_compilation=False, guard_s06=False):
    root = path.parent
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.labels.lock').open('a') as lock:
        flock(lock, LOCK_EX)
        guard = root/'numerical_guard_runtime.json'
        manifest = path/'protocol.json'
        if not (path/'complete.json').is_file():
            collector = 's19_cube_retarget.py'
            registered_guard = task == 'S06' and root.name in S06_NUMERICAL_GUARD_MAPPINGS
            if guard_s06 or registered_guard or guard.is_file():
                if task != 'S06' or split_compilation:
                    raise ValueError('The numerical branch guard only applies to the S06 label evaluator')
                collector = 'collect_s19_s06_guarded_labels.py'
                save(guard, dict(task=task, guard_sha256=digest(ROOT/'scripts'/collector)), freeze=True)
            if path.exists() and not manifest.is_file():
                path.rename(path.with_name(f'{path.name}.interrupted.{time_ns()}'))
            resume = ('--resume',) if manifest.is_file() else ()
            execution = ('--split-compilation',) if split_compilation else ()
            wait_for_memory(minimum, f'{task} labels')
            run(collector, '--task', task, '--model', model, '--reference', source,
                '--output', path, *label_options(template), *resume, *execution)
        current = read(manifest)
        replaced = {'model', 'reference', 'model_sha256', 'reference_sha256', 'collector_sha256'}
        if ({k: v for k, v in current.items() if k not in replaced}
                != {k: v for k, v in template.items() if k not in replaced}
                or (current['model_sha256'], current['reference_sha256']) != (digest(model), digest(source))):
            raise ValueError(f'Label population or physics changed at {path}')


def mapped_reference(task, model, source, minimum):
    output = SUITE/'S19'/task/'development_history'
    final_fit = output.parent/'map_R1'
    final = read(final_fit/'fit.json')
    model_hash, source_hash = digest(model), digest(source)
    key = sha256(f'{model_hash}:{source_hash}'.encode()).hexdigest()
    root = output/'mapping'/key
    fitted = root/'fit'
    if (model_hash, source_hash) == (final['model_sha256'], final['source_sha256']):
        fitted = final_fit
    elif not (fitted/'fit.json').is_file():
        for split in ('train', 'valid'):
            template = read(output.parent/f'labels_{split}'/'protocol.json')
            prepare_labels(task, model, source, root/split, template, minimum)
        with (root/'.fit.lock').open('a') as lock:
            flock(lock, LOCK_EX)
            if not (fitted/'fit.json').is_file():
                prepared = (fitted/'reference_bank.json').is_file()
                if fitted.exists() and not prepared:
                    fitted.rename(fitted.with_name(f'fit.interrupted.{time_ns()}'))
                wait_for_memory(minimum, f'{task} fit')
                options = ('--task', task, '--model', model, '--reference', source,
                           '--output', fitted, '--train', root/'train', '--valid', root/'valid')
                rank_python = environ.get('S19_PAD_RANK_PYTHON')
                if rank_python and not prepared:
                    run('fit_s19_cube_retarget.py', *options, '--phase', 'geometry')
                    prepared = True
                phase = ('--phase', 'rank') if prepared else ()
                run('fit_s19_cube_retarget.py', *options, *phase, python=rank_python)
    fit = read(fitted/'fit.json')
    mapped = fitted/'recovery_reference.npz'
    if ((fit['task'], fit['model_sha256'], fit['source_sha256']) != (task, model_hash, source_hash)
            or digest(mapped) != fit['methods']['recovery']['ref_sha256']):
        raise ValueError(f'Unexpected mapping at {fitted}')
    return mapped, digest(fitted/'fit.json')


def matched_split(archived, left, right):
    split = max(2, len(archived)*3//4)
    common = left.keys() & right.keys()
    train = [seed for seed in archived[:split] if seed in common]
    validation = [seed for seed in archived[split:] if seed in common]
    for count in range(len(common), 3, -1):
        training_count = max(2, count*3//4)
        validation_count = count-training_count
        if training_count <= len(train) and validation_count <= len(validation):
            return train[:training_count], validation[:validation_count]
    return [], []


def save_dataset(folder, seeds, samples, metadata):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'trajectories.npz'
    manifest = folder/'dataset_manifest.json'
    if manifest.is_file():
        if read(manifest) != dict(metadata, dataset_sha256=digest(path)):
            raise ValueError(f'Demonstration dataset changed at {path}')
    else:
        temporary = path.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, **{key: np.stack([samples[seed][key] for seed in seeds]) for key in ARRAYS})
        temporary.replace(path)
        save(manifest, dict(metadata, dataset_sha256=digest(path)))
    return path


def teacher_collection(task, archive, seeds, model, reference, folder, minimum):
    receipts = [folder/f'batch_{offset:03}.json' for offset in range(0, len(seeds), BATCH)]
    if not all(path.is_file() for path in receipts):
        wait_for_memory(minimum, f'{task} BC demonstrations')
        run('collect_s19_pad_demos.py', '--task', task, '--archive', archive, '--model', model,
            '--reference', reference, '--output', folder)
    protocol, initial, samples = load_collection(folder)
    if (protocol['task'] != task or protocol['seeds'] != seeds
            or protocol['archive_config_sha256'] != digest(archive) or protocol['model_sha256'] != digest(model)
            or protocol['reference_sha256'] != digest(reference)):
        raise ValueError(f'Unexpected replay collection at {folder}')
    return initial, samples, [digest(path) for path in receipts]


def paired_guidance(task, teacher, model, original, mapped, minimum):
    archive = teacher.parent/'run_config.json'
    meta = read(teacher.parent/'dataset_manifest.json')
    source = read(archive)
    total = source['eval_count']
    seeds = list(range(source['eval_start'], source['eval_start']+total))
    collection = SUITE/'S19'/task/'development_history'/f'guided_demos_{teacher.parent.name}'
    samples, initials, references = {}, {}, dict(zip(MODES, (original, mapped), strict=True))
    bindings = {}
    for arm, reference in references.items():
        initials[arm], samples[arm], bindings[arm] = teacher_collection(
            task, archive, seeds, model, reference, collection/arm, minimum)
    np.testing.assert_array_equal(initials['original'], initials['recovery'])
    training, validation = matched_split(meta['seeds'], samples['original'], samples['recovery'])
    selection = dict(candidate_seeds=seeds, archived_qualified=meta['seeds'],
                     cpu_qualified={arm: list(data) for arm, data in samples.items()},
                     training_seeds=training, validation_seeds=validation,
                     archived_dataset_sha256=digest(teacher), cpu_batch_receipt_sha256=bindings,
                     exact_reset_match=True, sufficient_for_bc=bool(training))
    save(collection/'selection.json', selection, freeze=True)
    if not training:
        return {}, selection
    selected = training+validation
    datasets = {}
    for arm, reference in references.items():
        provenance = {**meta, 'reference_sha256': digest(reference), 'seeds': selected,
                      'selection_sha256': digest(collection/'selection.json')}
        datasets[arm] = save_dataset(collection/arm/'paired', selected, samples[arm], provenance)
    return datasets, selection


def d02_inputs():
    folder = SUITE/'S06/D02_dt25_demonstrations'
    archive = folder/'run_config.json'
    config = read(archive)
    model, source = (Path(config[key]) for key in ('model', 'reference'))
    step = folder/'step_000000000'
    episodes = read(step/'episodes.json')
    seeds = list(range(config['eval_start'], config['eval_start']+config['eval_count']))
    if (config['method'] != 'collect' or config['steps'] != 0 or len(seeds) != 24
            or digest(model) != config['model_sha256'] or digest(source) != config['reference_sha256']
            or [r['seed'] for r in episodes] != seeds or any(r['success30'] for r in episodes)
            or (folder/'dataset_manifest.json').exists() or (folder/'trajectories.npz').exists()):
        raise ValueError('D02 differs from its original failed demonstration collection')
    with np.load(step/'initial_states.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(data['seeds'], seeds)
        initial = data['qpos']
    return dict(seeds=seeds, source_config=str(archive), source_config_sha256=digest(archive),
                source_episodes_sha256=digest(step/'episodes.json'), historical_qualified=0,
                model=str(model), reference=str(source)), initial


def replay_d02(root, plan, archive_reset, minimum):
    model, source = Path(plan['model']), Path(plan['reference'])
    mapped, fit_hash = mapped_reference('S06', model, source, minimum)
    results, resets = {}, {}
    for arm, reference in zip(MODES, (source, mapped), strict=True):
        resets[arm], samples, receipts = teacher_collection('S06', Path(plan['source_config']),
            plan['seeds'], model, reference, root/arm, minimum)
        np.testing.assert_allclose(resets[arm], archive_reset, atol=2e-7, rtol=0)
        results[arm] = dict(qualified_seeds=list(samples), receipt_sha256=receipts, reference_sha256=digest(reference))
    np.testing.assert_array_equal(resets['original'], resets['recovery'])
    save(root/'comparison.json', dict(**plan, paired=results, fit_sha256=fit_hash), freeze=True)


def replay_interrupted_training(root, arm, options):
    root.mkdir(parents=True, exist_ok=True)
    log = root/f'{arm}.log'
    receipt = root/f'{arm}_physics_stop.json'
    command = [sys.executable, '-u', str(ROOT/'scripts/train_s19_cube.py'), *map(str, options)]
    if receipt.is_file():
        result = read(receipt)
        old_command = [arg for arg in result['command'] if arg != '--resume']
        if (result['log_sha256'] != digest(log) or result['diagnostic'] not in PHYSICS_ERRORS
                or old_command != [arg for arg in command if arg != '--resume']):
            raise ValueError(f'Invalid physical-stop evidence at {receipt}')
        return result
    with log.open('a+b') as stream:
        stream.seek(0, 2)
        first = stream.tell()
        process = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        stream.seek(first)
        output = stream.read().decode(errors='replace')
    if not process.returncode:
        return None
    diagnostic = next((reason for reason in PHYSICS_ERRORS if reason in output), None)
    if diagnostic is None:
        raise subprocess.CalledProcessError(process.returncode, command)
    result = dict(command=command, diagnostic=diagnostic, log_sha256=digest(log),
                  returncode=process.returncode)
    save(receipt, result, freeze=True)
    return result


def e01_inputs(task):
    archive = SUITE/task/'E01_independent'
    plan = read(archive/'selection.json')
    seeds = plan['eval_seeds'] if task == 'S05' else plan['seeds']
    if seeds != list(range(seeds[0], seeds[0]+len(seeds))):
        raise ValueError(f'Expected a contiguous E01 test population at {archive}')
    points, initial = {}, None
    for name in ('bc_only', 'guided'):
        path = archive/name
        config = read(path/'run_config.json')
        checkpoint = Path(config['checkpoint'])
        if (checkpoint.parent.parent.name != SELECTED_GUIDED[task]
                or config['checkpoint_sha256'] != digest(checkpoint)
                or config['model_sha256'] != plan['model_sha256']
                or config['reference_sha256'] != plan['reference_sha256']
                or (config['eval_start'], config['eval_count']) != (seeds[0], len(seeds))):
            raise ValueError(f'E01 source policy differs from the selected training recipe: {path}')
        step = int(checkpoint.parent.name.removeprefix('step_'))
        if (name == 'bc_only') != (step == 0):
            raise ValueError(f'Unexpected E01 checkpoint role at {path}')
        evidence = path/'step_000000000'
        episodes = read(evidence/'episodes.json')
        with np.load(evidence/'initial_states.npz', allow_pickle=False) as data:
            np.testing.assert_array_equal(data['seeds'], seeds)
            reset = data['qpos']
            if initial is not None:
                np.testing.assert_array_equal(reset, initial)
            initial = reset
        if ([row['seed'] for row in episodes] != seeds
                or any(type(row['success30']) is not bool for row in episodes)):
            raise ValueError(f'E01 episodes differ from the archived outcomes: {evidence}')
        points[str(step)] = dict(successes=sum(row['success30'] for row in episodes),
                            episodes_sha256=digest(evidence/'episodes.json'),
                            checkpoint_sha256=digest(checkpoint))
    return dict(seeds=seeds, steps=list(map(int, points)), archive_selection_sha256=digest(archive/'selection.json'),
                archived=points), initial


def compare_e01(task, root, plan, archived_reset, minimum):
    seeds, steps = plan['seeds'], plan['steps']
    scores, verified = {}, {}
    paired_reset = None
    for arm in MODES:
        training, target = root/arm, root/f'heldout_{arm}'
        if not (target/'complete.json').is_file():
            wait_for_memory(minimum, f'{task} guided E01')
            run('evaluate_s19_cube.py', '--task', task, '--run', training, '--output', target,
                '--steps', *steps, '--seed-start', seeds[0], '--count', len(seeds), '--benchmarks', 'B0_nominal',
                '--save-initial-states', '--resume')
        protocol, complete = (read(target/name) for name in ('protocol.json', 'complete.json'))
        config = read(training/'run_config.json')
        if (Path(protocol['run']).resolve() != training or protocol['task'] != task
                or protocol['seeds'] != seeds or protocol['steps'] != steps or protocol['benchmark'] != ['B0_nominal']
                or protocol['training_backend'] != 'cpu' or protocol['evaluation_backend'] != 'cpu'
                or protocol['model_sha256'] != config['model_sha256']
                or protocol['reference_sha256'] != config['reference_sha256']
                or complete['episodes'] != len(steps)*len(seeds)):
            raise ValueError(f'Guided E01 uses different weights or test conditions at {target}')
        with (target/'metrics.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        if [(row['benchmark'], int(row['step'])) for row in rows] != [('B0_nominal', step) for step in steps]:
            raise ValueError(f'Guided E01 evaluated a different checkpoint grid at {target}')
        scores[arm], verified[arm] = {}, {}
        for step, row in zip(steps, rows, strict=True):
            result = target/f'B0_nominal_step_{step:09d}.json'
            with np.load(result.with_name(f'{result.stem}_initial.npz'), allow_pickle=False) as data:
                np.testing.assert_array_equal(data['seeds'], seeds)
                reset = data['qpos']
                np.testing.assert_allclose(reset, archived_reset, atol=2e-7, rtol=0)
                if paired_reset is not None:
                    np.testing.assert_array_equal(reset, paired_reset)
                paired_reset = reset
            weight = training/f'step_{step:09d}'/'params.pkl'
            cases = read(result)
            if ([row['seed'] for row in cases] != seeds or any(type(row['success30']) is not bool for row in cases)
                    or digest(weight) != protocol['checkpoint_sha256'][str(step)]):
                raise ValueError(f'Guided E01 scoring or checkpoint changed at {result}')
            scores[arm][step] = {row['seed']: int(row['success30']) for row in cases}
            successes = sum(scores[arm][step].values())
            if not np.isclose(float(row['clean_success30']), successes/len(seeds)):
                raise ValueError(f'Guided E01 scoring disagrees with the episode data at {result}')
            verified[arm][str(step)] = dict(successes=successes, episodes_sha256=digest(result))
    results = {str(step): paired(scores['recovery'][step], scores['original'][step]) for step in steps}
    save(root/'heldout_comparison.json', dict(**plan, arms=verified, differences=results), freeze=True)


def rerun(task, root, item, minimum):
    recipe = item['recipe']
    model, source = (Path(item[key]) for key in ('model', 'reference'))
    mapped, fit_sha256 = mapped_reference(task, model, source, minimum)
    guided = 'source_dataset' in item
    method = 'guided' if guided else 'residual'
    result = dict(item, fit_sha256=fit_sha256)
    datasets = {}
    if guided:
        datasets, result['demonstrations'] = paired_guidance(task, Path(item['source_dataset']), model, source,
                                                             mapped, minimum)
        if not datasets:
            root.mkdir(parents=True, exist_ok=True)
            return dict(result, status='insufficient_paired_demonstrations')
    curves, starts, stops = {}, {}, {}
    for arm, reference in zip(MODES, (source, mapped), strict=True):
        out = root/arm
        config_path = out/'run_config.json'
        if not (out/'summary.json').is_file():
            if out.exists() and not config_path.is_file():
                out.rename(out.with_name(f'{arm}.interrupted.{time_ns()}'))
            options = [arg for key, value in recipe.items() for arg in (f'--{key.replace("_", "-")}', value)]
            resume = ('--resume',) if config_path.is_file() else ()
            dataset = ('--dataset', datasets[arm]) if guided else ()
            command = ('--task', task, '--method', method, '--model', model, '--reference', reference,
                       '--output', out, *options, *dataset, *resume)
            if not (root/f'{arm}_physics_stop.json').is_file():
                wait_for_memory(minimum, f'{task} PPO')
            if 'archival_stop' in item:
                failure = replay_interrupted_training(root, arm, command)
                if failure is not None:
                    stops[arm] = failure
            else:
                run('train_s19_cube.py', *command)
        if arm in stops and not config_path.is_file():
            continue
        config = read(config_path)
        if (config['task'] != task or config['method'] != method or config['backend'] != 'cpu'
                or config['model_sha256'] != digest(model) or config['reference_sha256'] != digest(reference)
                or (guided and config['dataset_sha256'] != digest(datasets[arm]))
                or any(config[key] != value for key, value in recipe.items())):
            raise ValueError(f'{task} run changed the registered comparison at {out}')
        through = None
        if arm in stops:
            metrics = out/'metrics.csv'
            if not metrics.is_file():
                continue
            with metrics.open() as stream:
                through = max(int(row['step']) for row in csv.DictReader(stream))
        else:
            summary = read(out/'summary.json')
            if summary['status'] != 'completed' or summary['final_step'] != recipe['steps']:
                raise ValueError(f'{task} did not complete the registered budget at {out}')
        curves[arm], starts[arm] = checked_curve(out, recipe, through=through)
    matched = len(starts) == len(MODES)
    if matched:
        np.testing.assert_array_equal(starts['original'], starts['recovery'])
    if stops:
        return dict(result, status='verified_physics_stop', physics_stops=stops,
                    same_development_initial_states=matched, curves=curves)
    return dict(result, status='completed', same_development_initial_states=matched, curves=curves)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=STUDIES)
    parser.add_argument('--method', choices=('residual', 'guided'), default='residual')
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--only', nargs='+')
    parser.add_argument('--minimum-memory-kib', type=int, default=5_500_000)
    args = parser.parse_args()
    if args.minimum_memory_kib < 1:
        parser.error('The available-memory threshold must be positive')
    task = args.task
    archived = archive_recipes(task, args.method)
    additional = archive_recipes(task, args.method, additional=True)
    recipes = {**archived, **additional}
    if args.only and not set(args.only) <= recipes.keys():
        parser.error(f'Unknown {task} recipe. Choose from {", ".join(recipes)}')
    output = SUITE/'S19'/task/'development_history'
    output.mkdir(parents=True, exist_ok=True)
    manifest = 'guided_archive.json' if args.method == 'guided' else 'archive.json'
    save(output/manifest, archived, freeze=True)
    if additional:
        save(output/f'additional_{manifest}', additional, freeze=True)
    if args.method == 'guided':
        heldout, archived_reset = e01_inputs(task)
        save(output/'guided_e01_archive.json', heldout, freeze=True)
    include_d02 = task == 'S06' and args.method == 'residual' and not args.only
    if include_d02:
        d02, d02_reset = d02_inputs()
        save(output/'d02_archive.json', d02, freeze=True)
    if args.audit:
        print(f'Verified {len(recipes)} archived {task} {args.method} PPO recipes')
        return
    failed = []
    for name in args.only or recipes:
        print(f'START {task} {name}', flush=True)
        try:
            root = output/name
            comparison = rerun(task, root, recipes[name], args.minimum_memory_kib)
            save(root/'comparison.json', comparison, freeze=True)
            if args.method == 'guided' and name == SELECTED_GUIDED[task] and comparison['status'] == 'completed':
                compare_e01(task, root, heldout, archived_reset, args.minimum_memory_kib)
            print(f'{task} {name} {comparison["status"]}', flush=True)
            if comparison['status'] not in ('completed', 'verified_physics_stop'):
                failed.append(name)
        except (OSError, subprocess.CalledProcessError, ValueError) as error:
            print(f'INCOMPLETE {task} {name}: {error}', flush=True)
            failed.append(name)
    if include_d02:
        try:
            replay_d02(output/'D02_dt25_demonstrations', d02, d02_reset, args.minimum_memory_kib)
        except (OSError, subprocess.CalledProcessError, ValueError) as error:
            print(f'INCOMPLETE S06 D02 demonstrations: {error}', flush=True)
            failed.append('D02_dt25_demonstrations')
    if failed:
        raise RuntimeError(f'Incomplete {task} runs: {", ".join(failed)}')


if __name__ == '__main__':
    main()
