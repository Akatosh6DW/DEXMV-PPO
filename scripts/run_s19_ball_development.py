"""Repeat the original short-budget S17 ball training and held-out panels."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from report_s19_cube import convergence, paired
from run_s19_ball_matrix import DEFAULT_FIT, PYTHON, REFERENCE, ROOT, lock_output
from run_s19_early_cube import wait_for_memory
from run_s19_guidance_history import digest, read, save


ARCHIVE = REFERENCE.parent
OUTPUT = ROOT/'artifacts/orca_benchmark_suite/S19/ball/S17_development'
MATERIALS = ('rigid', 'soft')


def verify(directory, settings, *, zero_prefix=False):
    with (directory/'metrics.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    horizon = settings['steps']
    complete = not zero_prefix and read(directory/'summary.json')['status'] == 'completed'
    steps = list(range(0, horizon+1, horizon//(settings['evals']-1))) if horizon and complete else [0]
    if (not complete and not zero_prefix) or [int(row['step']) for row in rows] != steps:
        raise ValueError(f'Incomplete original S17 checkpoint series at {directory}')
    seeds = list(range(settings['start'], settings['start'] + settings['count']))
    scores = []
    for step, row in zip(steps, rows, strict=True):
        point = directory/f'step_{step:09d}'
        data = read(point/'episodes.json')
        if ([episode['seed'] for episode in data] != seeds
                or (settings['method'] != 'reference' and not (point/'params.pkl').is_file())
                or any(episode['push_n'] != settings['issue_push'] or episode['jitter_m'] != settings['jitter']
                       or episode['preload'] != settings['preload'] for episode in data)):
            raise ValueError(f'Original S17 evaluation population or controls differ at {point}')
        score = sum(episode['success'] for episode in data)/len(data)
        if score != float(row['success']):
            raise ValueError(f'Legacy success scores disagree at {point}')
        scores.append(score)
    result = convergence(np.asarray(steps), np.asarray(scores), .75) if len(steps) > 1 else None
    return dict(steps=steps, success=scores, curve=result, cases=seeds)


def archive_job(key, *, zero_prefix=False):
    directory = ARCHIVE/key
    arguments = read(directory/'config.json')['arguments']
    if (ROOT/arguments['output']).resolve() != directory or Path(arguments['plan']).resolve() != ARCHIVE/'inputs/grasp_plan.json':
        raise ValueError(f'Different original S17 task binding at {directory}')
    arguments = dict(arguments, workers=1)
    arguments.pop('output')
    checkpoint = arguments.pop('checkpoint')
    parent = None
    if checkpoint:
        path = (ROOT/checkpoint).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        parent = str(path.relative_to(ARCHIVE))
    if arguments['dataset']:
        arguments['dataset'] = str((ROOT/arguments['dataset']).resolve())
        if not Path(arguments['dataset']).is_file():
            raise FileNotFoundError(arguments['dataset'])
    record = verify(directory, arguments, zero_prefix=zero_prefix)
    if record['curve'] is not None:
        # Preserve the archived protocol schema while reporting the newer
        # sustained-through-end metrics for the replay results.
        record['curve'].pop('first_step_sustained_to_end')
        record['curve'].pop('confirmation_step_sustained_to_end')
    return dict(source=key, settings=arguments, parent=parent, mode='original',
                model_sha256=digest(directory/'model.xml'), archived=record)


def mapped(job, *, parent=None, **settings):
    return dict(job, settings=dict(job['settings'], **settings), parent=parent, mode='recovery', archived=None)


def with_prefix(path, prefix='recovery_'):
    if path is None:
        return None
    material, name, *rest = path.split('/')
    return '/'.join((material, prefix+name, *rest))


def plan_runs(fit):
    registry = read(ARCHIVE/'results.json')
    mapping = read(fit)
    source_sha = digest(ARCHIVE/'inputs/grasp_plan.json')
    if mapping['version'] != 'S19-ball-map-1' or mapping['source_sha256'] != source_sha:
        raise ValueError('The S19 fit uses a different source video grasp plan')
    groups = {kind: {f'{material}/{name}': archive_job(f'{material}/{name}')
                     for material in MATERIALS for name in registry[kind][material]}
              for kind in ('training', 'heldout')}
    if len(groups['training']) != 39 or len(groups['heldout']) != 69:
        raise ValueError('Unexpected legacy S17 training or held-out coverage')

    for kind, jobs in groups.items():
        for key, job in list(jobs.items()):
            if job['settings']['method'] in ('residual', 'reference'):
                jobs[with_prefix(key)] = mapped(job, parent=with_prefix(job['parent']))
    for seed in range(3):
        near = f'rigid/curriculum_s{seed}_near'
        full = f'rigid/curriculum_s{seed}_full'
        flat = f'rigid/flat_restart_s{seed}_full'
        flat_start = f'rigid/recovery_flat_restart_s{seed}_start'
        near_job, full_job, flat_job = (groups['training'][key] for key in (near, full, flat))
        options = dict(method='residual', std=.20)
        groups['training'][with_prefix(near)] = mapped(near_job, **options)
        groups['training'][with_prefix(full)] = mapped(full_job, parent=with_prefix(full_job['parent']), **options)
        groups['training'][flat_start] = mapped(near_job, course=1., **options)
        groups['training'][with_prefix(flat)] = mapped(flat_job, parent=f'{flat_start}/step_000010240/params.pkl',
                                                         **options)
        panel = f'rigid/heldout_curriculum_s{seed}'
        existing = groups['heldout'][panel]
        flat_panel = f'rigid/heldout_flat_restart_s{seed}'
        groups['heldout'][with_prefix(panel)] = mapped(existing, parent=with_prefix(existing['parent']), **options)
        groups['heldout'][flat_panel] = dict(existing, parent=f'{flat}/step_000010240/params.pkl', archived=None)
        groups['heldout'][with_prefix(flat_panel)] = mapped(existing,
            parent=f'{with_prefix(flat)}/step_000010240/params.pkl', **options)
    jobs = {key: job for group in groups.values() for key, job in group.items()}
    for key, job in jobs.items():
        if job['parent']:
            parent = str(Path(job['parent']).parents[1])
            if parent not in groups['training'] or parent == key:
                raise ValueError(f'Invalid legacy S17 checkpoint dependency for {key}')
    return dict(fit_sha256=digest(fit), source_sha256=source_sha, groups=groups)


def remapped_phase_dataset(source, fit):
    from s17_ball import DT, END_SEC, PHASE_OBS_COLUMN
    from s19_ball_worker import load_plan, make_sim

    phase_dir = OUTPUT/'phase_bc_labels'
    phase_dir.mkdir(parents=True, exist_ok=True)
    dataset = phase_dir/'demonstrations.npz'
    provenance = dataset.with_suffix('.json')
    context = read(fit)
    source_plan = ARCHIVE/'inputs/grasp_plan.json'
    if context['version'] != 'S19-ball-map-1' or context['source_sha256'] != digest(source_plan):
        raise ValueError('The phase-only replay uses the original S17 grasp video')
    modes = context['methods']
    mappings = [modes[mode]['mapping']['soft_s17'] for mode in ('original', 'recovery')]
    if any(mapping[0] or mapping[3] for mapping in mappings):
        raise ValueError('This phase-only replay uses the original wrist and closure timing')
    with np.load(source, allow_pickle=False) as archive:
        obs, original_actions = archive['obs'], archive['action']
    setup = read(source.parent/'config.json')
    teacher = read(source.with_suffix('.json'))
    seeds = [row['seed'] for row in teacher if row['success']]
    expected = list(range(setup['arguments']['start'], setup['arguments']['start']+16))
    if seeds != expected or obs.shape != (16,181,80) or original_actions.shape != (16,181,17):
        raise ValueError('The original phase-only teacher samples differ from the frozen cohort')
    times, index = np.unique(obs[...,PHASE_OBS_COLUMN].astype(np.float64)*END_SEC+DT, return_inverse=True)
    targets = []
    for mapping in mappings:
        sim = make_sim(load_plan(source_plan), setup['native']['physics'], mapping)
        sim.reset(seeds[0], jitter=setup['native']['jitter'], preload=setup['native']['preload'])
        actions = np.asarray([sim.normalize(sim.reference(t)) for t in times])[index]
        targets.append(actions.reshape(original_actions.shape))
    original_error = float(np.max(np.abs(targets[0]-original_actions)))
    if original_error > 1e-6:
        raise ValueError('S17 teacher targets no longer reproduce from the recorded phases')
    if not dataset.is_file():
        pending = dataset.with_suffix('.tmp.npz')
        np.savez_compressed(pending, obs=obs, action=targets[1])
        pending.replace(dataset)
    with np.load(dataset, allow_pickle=False) as actual:
        np.testing.assert_array_equal(actual['obs'], obs)
        np.testing.assert_array_equal(actual['action'], targets[1])
    save(provenance, dict(dataset_sha256=digest(dataset), source_dataset_sha256=digest(source),
                          fit_sha256=digest(fit), source_seeds=seeds, original_max_error=original_error,
                          max_action_change=float(np.max(np.abs(targets[1]-original_actions))),
                          changed_input='phase-conditioned action labels', mapping=mappings[1]), freeze=True)
    return dataset, provenance


def plan_ablations(fit):
    sources = {'rigid/early_smoke': 'rigid_smoke', 'soft/early_smoke': 'soft_smoke',
               'soft/hold_only': 'soft_hold_only_s0', 'soft/phase_bc': 'soft_bc_phase_only_s0',
               'soft/phase_bc_retry': 'soft_bc_phase_only_retry_s0'}
    jobs = {key: archive_job(f'development/{name}', zero_prefix=key == 'soft/phase_bc')
            for key,name in sources.items()}
    partial = ARCHIVE/'development/soft_bc_phase_only_s0'
    if (partial/'summary.json').exists() or (partial/'step_000005120/params.pkl').exists():
        raise ValueError('The original phase BC interruption record changed')
    phase_bc, retry = jobs['soft/phase_bc'], jobs['soft/phase_bc_retry']
    if (phase_bc['settings']['steps'] != 10240 or retry['settings']['steps'] != 2560
            or retry['parent'] != 'development/soft_bc_phase_only_s0/step_000000000/params.pkl'
            or jobs['soft/hold_only']['settings']['residual_after'] != 5.7):
        raise ValueError('The original early S17 ablation recipes changed')
    retry['parent'] = 'soft/phase_bc/step_000000000/params.pkl'
    dataset, proof = remapped_phase_dataset(Path(phase_bc['settings']['dataset']), fit)
    for key, job in list(jobs.items()):
        overrides = {'dataset': str(dataset)} if key == 'soft/phase_bc' else {}
        jobs[with_prefix(key)] = mapped(job, parent=with_prefix(job['parent']), **overrides)
    return dict(fit_sha256=digest(fit), phase_labels_sha256=digest(proof),
                archived_interruption=dict(job='soft/phase_bc', last_committed_step=0,
                                           planned_steps=10240, retry_steps=2560),
                groups=dict(training=jobs, heldout={}))


def run_native_reference(key, job, directory, settings, fit):
    """Use the original native scorer directly for probes that have no PPO state."""
    from probe_s17_ball import load_plan, replay
    from s19_ball_recovery_labels import MAPPINGS
    from s19_ball_worker import make_sim

    if settings['steps'] or settings['checkpoint'] or settings['dataset']:
        raise ValueError('A fixed-reference probe cannot use a dataset, PPO state or online budget')
    record = read(fit)
    plan = Path(settings['plan'])
    context = f"{key.split('/')[0]}_s17"
    method = record['methods'][job['mode']]
    candidate = method['by_context'][context]
    mapping = method['mapping'][context]
    archive = ARCHIVE/job['source']
    original_cases = archive/'step_000000000/episodes.json'
    if (record['source_sha256'] != digest(plan) or tuple(mapping) != MAPPINGS[candidate]
            or (job['mode'] == 'original' and candidate != 0)):
        raise ValueError(f'Unexpected historical mapping for {key}')
    archived_native = read(archive/'config.json')['native']
    physics = archived_native['physics']
    if any(settings.get(name) != value for name, value in physics.items()):
        raise ValueError(f'Archived physics and replay settings disagree at {archive}')
    sim = make_sim(load_plan(plan), physics, mapping)
    if sha256(sim.xml.encode()).hexdigest() != job['model_sha256']:
        raise ValueError(f'Native fixed reference compiled a different historical scene for {key}')
    seeds = list(range(settings['start'], settings['start']+settings['count']))
    binding = dict(fit_sha256=digest(fit), plan_sha256=digest(plan), model_sha256=job['model_sha256'],
                   archived_cases_sha256=digest(original_cases), settings=settings, seeds=seeds,
                   mode=job['mode'], candidate=candidate, mapping=mapping, online_steps=0,
                   scorer_sha256=digest(ROOT/'scripts/probe_s17_ball.py'))
    archive_cases = read(original_cases)
    point = directory/'step_000000000'
    point.mkdir(parents=True, exist_ok=True)
    save(directory/'native_reference.json', binding, freeze=True)
    episodes = point/'episodes.json'
    rows = read(episodes) if episodes.is_file() else []
    if ([row['seed'] for row in rows] != seeds[:len(rows)] or [row['seed'] for row in archive_cases] != seeds
            or any(row['push_n'] != settings['issue_push'] or row['jitter_m'] != settings['jitter']
                   or row['preload'] != settings['preload'] for row in rows)):
        raise ValueError(f'Invalid committed native reference cases at {point}')
    if rows and not (point/'trajectory.npz').is_file():
        raise ValueError(f'Missing committed native reference preview at {point}')
    if (directory/'summary.json').is_file():
        if digest(directory/'model.xml') != binding['model_sha256']:
            raise ValueError(f'Archived native reference model changed for {key}')
        return verify(directory, settings)

    (directory/'model.xml').write_text(sim.xml)
    save(directory/'config.json', dict(arguments=settings, native=archived_native), freeze=True)
    for seed in seeds[len(rows):]:
        row, trajectory = replay(sim, seed, jitter=settings['jitter'], push=settings['issue_push'],
                                 preload=settings['preload'], course=settings['course'], trace=seed == seeds[0])
        if trajectory is not None:
            np.savez_compressed(point/'trajectory.npz', **trajectory)
        rows.append(json.loads(json.dumps(row, default=lambda value: value.tolist())))
        save(episodes, rows)
    same_scores = sum(old['success'] == new['success'] for old, new in zip(archive_cases, rows, strict=True))
    exact_common_fields = sum(all(old[name] == new[name] for name in old.keys() & new.keys())
                              for old, new in zip(archive_cases, rows, strict=True))
    if job['mode'] == 'original' and same_scores != len(rows):
        raise ValueError(f'Native original reference did not reproduce the historical scores for {key}')
    metrics = dict(step=0, success=sum(row['success'] for row in rows)/len(rows),
                   lift=float(np.mean([row['lifted'] for row in rows])),
                   hold_sec=float(np.mean([row['terminal_hold_sec'] for row in rows])),
                   peak_strain=max(row['peak_strain'] for row in rows),
                   peak_force_n=max(row['peak_force_n'] for row in rows),
                   peak_depth_m=max(row['peak_penetration_m'] for row in rows),
                   post_release_bad_force_n=max(row['post_release_forbidden_force_n'] for row in rows),
                   numerical_failures=sum(not row['numerical_ok'] for row in rows),
                   return_mean=float(np.mean([row['return_sum'] for row in rows])))
    with (directory/'metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics))
        writer.writeheader()
        writer.writerow(metrics)
    save(directory/'summary.json', dict(status='completed', rows=[metrics],
         archived_outcome_agreement=same_scores, archived_exact_common_fields=exact_common_fields,
         source_binding_sha256=digest(directory/'native_reference.json')))
    return verify(directory, settings)


def run_job(key, job, fit, minimum_memory):
    directory = OUTPUT/key
    settings = dict(job['settings'], output=str(directory))
    settings['checkpoint'] = str(OUTPUT/job['parent']) if job['parent'] else None
    if settings['method'] == 'reference' and ((directory/'native_reference.json').is_file()
                                             or not (directory/'summary.json').is_file()):
        with lock_output(directory):
            if not (directory/'summary.json').is_file():
                wait_for_memory(minimum_memory, 'S17 legacy fixed reference')
            return run_native_reference(key, job, directory, settings, fit)
    if not (directory/'summary.json').is_file():
        wait_for_memory(minimum_memory, 'S17 legacy ball')
        resume = (directory/'s19_resume.json').is_file()
        if directory.exists() and not resume:
            directory.rename(directory.with_name(f'{directory.name}.interrupted.{time.time_ns()}'))
        directory.parent.mkdir(parents=True, exist_ok=True)
        command = [str(PYTHON), str(ROOT/'scripts/s19_ball_development_entry.py'),
                   '--fit', str(fit), '--material', key.split('/')[0], '--mapping', job['mode']]
        if resume:
            command.append('--resume')
        for name, value in settings.items():
            if value is not None and value is not False:
                command.append('--'+name.replace('_','-'))
                if value is not True:
                    command.append(str(value))
        with directory.with_name(directory.name+'.log').open('a') as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    current = read(directory/'config.json')['arguments']
    if (any(current[k] != v for k, v in settings.items())
            or digest(directory/'model.xml') != job['model_sha256']):
        raise ValueError(f'Legacy S17 rerun changed registered settings at {directory}')
    source = read(directory/'s19_resume.json')
    if source['mapping']['mode'] != job['mode'] or source['mapping']['fit_sha256'] != digest(fit):
        raise ValueError(f'Legacy S17 rerun changed the video mapping at {directory}')
    if settings['checkpoint'] and source['checkpoint_sha256'] != digest(Path(settings['checkpoint'])):
        raise ValueError(f'Legacy S17 rerun changed the checkpoint at {directory}')
    if settings['dataset'] and source['dataset_sha256'] != digest(Path(settings['dataset'])):
        raise ValueError(f'Legacy S17 rerun changed the BC dataset at {directory}')
    return verify(directory, settings)


def native_reference_pairs(plan, completed):
    from s17_ball import MAX_FORCE, MAX_PENETRATION, MAX_STRAIN

    comparisons = {}
    for name, job in plan['groups']['heldout'].items():
        if job['settings']['method'] != 'reference' or job['mode'] != 'original':
            continue
        matched = with_prefix(name)
        if name not in completed or matched not in completed:
            continue
        evidence = {}
        for key in (name, matched):
            path = OUTPUT/key
            binding = path/'native_reference.json'
            if not binding.is_file():
                break
            summary = read(path/'summary.json')
            rows = read(path/'step_000000000/episodes.json')
            spec = read(binding)
            if (digest(binding) != summary['source_binding_sha256'] or spec['fit_sha256'] != plan['fit_sha256']
                    or [row['seed'] for row in rows] != completed[key]['cases']):
                raise ValueError(f'Fixed-reference replay differs from the completed panel at {path}')
            evidence[key] = (spec, summary, rows)
        if len(evidence) != 2:
            continue
        left, history, before = evidence[name]
        right, _, after = evidence[matched]
        for field in ('model_sha256', 'archived_cases_sha256', 'seeds', 'scorer_sha256'):
            if left[field] != right[field]:
                raise ValueError(f'Fixed-reference replays use different {field} for {name}')
        scores = {}
        for field in ('success', 'success_with_peak_limits'):
            def outcomes(rows):
                return {row['seed']: int(row['success'] and (field == 'success' or (
                            row['peak_strain'] <= MAX_STRAIN and row['peak_force_n'] <= MAX_FORCE
                            and row['peak_penetration_m'] <= MAX_PENETRATION))) for row in rows}

            a, b = outcomes(before), outcomes(after)
            scores[field] = dict(original=sum(a.values()), recovery=sum(b.values()), **paired(b, a))
        comparisons[name] = dict(recovery_job=matched, seeds=left['seeds'], online_steps=0,
                                 archived_outcome_agreement=history['archived_outcome_agreement'],
                                 archived_exact_common_fields=history['archived_exact_common_fields'],
                                 scores=scores)
    return comparisons


def run_matrix(plan, fit, minimum_memory, progress_path, *, reference_only=False):
    complete = {}
    pending = dict(plan['groups']['training'], **plan['groups']['heldout'])
    if reference_only:
        pending = {key: job for key, job in pending.items() if job['settings']['method'] == 'reference'}
    while pending:
        ready = [(key, job) for key, job in pending.items()
                 if not job['parent'] or str(Path(job['parent']).parents[1]) in complete]
        if not ready:
            raise ValueError('The legacy S17 checkpoint chain could not be resolved')
        for key, job in ready:
            print('START', key, flush=True)
            complete[key] = run_job(key, job, fit, minimum_memory)
            del pending[key]
            pairs = []
            for name, measured in complete.items():
                reference, run = name.split('/')
                if not run.startswith('recovery_'):
                    continue
                control = complete.get(f'{reference}/{run.removeprefix("recovery_")}')
                if control is not None and measured['steps'] == control['steps'] and measured['cases'] == control['cases']:
                    comparison = dict(recovery=name, original_success=control['success'],
                                      recovery_success=measured['success'], steps=measured['steps'])
                    if measured['curve'] is not None:
                        a, b = measured['curve'], control['curve']
                        comparison.update(auc_delta=a['auc']-b['auc'],
                                          auc_above_start_delta=(a['auc']-a['first'])-(b['auc']-b['first']),
                                          recovery_confirmation=a['confirmation_step'],
                                          original_confirmation=b['confirmation_step'])
                    pairs.append(comparison)
            progress = dict(expected=len(complete)+len(pending), complete=len(complete),
                            curves=complete, matched_pairs=pairs)
            if reference_only:
                progress['native_reference_pairs'] = native_reference_pairs(plan, complete)
            save(progress_path, progress)
            print('DONE', key, complete[key]['success'], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, default=DEFAULT_FIT)
    parser.add_argument('--minimum-memory-kib', type=int, default=5_700_000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--audit-only', action='store_true')
    mode.add_argument('--ablations', action='store_true', help='Repeat the initial smoke and phase ablations')
    mode.add_argument('--reference-only', action='store_true', help='Run the registered fixed-reference panels')
    args = parser.parse_args()
    if args.minimum_memory_kib <= 0:
        parser.error('Available memory threshold must be positive')
    fit = args.fit.resolve()
    plan = plan_ablations(fit) if args.ablations else plan_runs(fit)
    prefix = 'ablation_' if args.ablations else ''
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save(OUTPUT/f'{prefix}protocol.json', plan, freeze=True)
    print({kind:len(jobs) for kind,jobs in plan['groups'].items()}, flush=True)
    if not args.audit_only:
        progress = 'reference_progress.json' if args.reference_only else f'{prefix}progress.json'
        with lock_output(OUTPUT/f'{prefix}matrix'):
            run_matrix(plan, fit, args.minimum_memory_kib, OUTPUT/progress, reference_only=args.reference_only)


if __name__ == '__main__':
    main()
