"""Check the bounded S12 evaluator against an archived transfer worker group."""

from argparse import ArgumentParser
from inspect import getsource
from pathlib import Path
from shutil import copyfile, copytree
import sys
from tempfile import TemporaryDirectory

import numpy as np

from run_s19_s12 import (EVALUATION_PROGRESS, OUTPUT, PANEL_BATCH, ROOT, audit_heldout,
                         check_committed_groups, check_panel, digest, entry, evaluate_panel, frozen,
                         frozen_condition, frozen_protocol, hold_output, keep_partial, mapping, read, write)


QUALIFICATION = OUTPUT/'replay_profile_20261129'
SOURCES = QUALIFICATION/'qualified_sources'


def qualify(condition, method, baseline=None):
    study, plan = frozen_protocol()
    seeds = study['conditions'][condition]['seeds']
    seed = study['train_seeds'][0]
    job, = (job for job in plan['jobs']
            if job['name'] == f'{condition}_{method}_s{seed}')
    archive = ROOT/job['output']
    archived_config = read(archive/'evaluation_config.json')
    checkpoint = ROOT/job['checkpoint']
    if job['checkpoint_sha256'] != digest(checkpoint):
        raise ValueError(f'S12 transfer checkpoint changed at {checkpoint}')
    candidate = baseline or archive
    if baseline is not None and not (baseline/'summary.json').is_file():
        run = Path(archived_config['source_run'])
        entry('evaluate', ('--run', run, '--checkpoint', checkpoint, '--condition', condition,
                           '--eval-start', seeds[0], '--eval-count', 1, '--physics-workers', 1,
                           '--output', candidate), resumable_evaluation=True)
    config_path = candidate/'evaluation_config.json'
    config = read(config_path)
    workers = config['physics_workers']
    model = candidate/'model.xml'
    count = config['eval_count']
    bound_fields = ('source_config_sha256', 'reference_sha256', 'model_sha256', 'soft_config', 'jitter', 'changes')
    if (config['checkpoint_sha256'] != job['checkpoint_sha256']
            or config['method'] != method or config['condition'] != condition
            or config['eval_start'] != seeds[0] or not 0 < workers <= count <= len(seeds)
            or config['model_sha256'] != digest(model)
            or any(config[key] != archived_config[key] for key in bound_fields)):
        raise ValueError(f'S12 transfer inputs changed at {candidate}')

    group = seeds[:workers]
    expected = read(candidate/'episodes.json')[:workers]
    return replay_cases(candidate, config, checkpoint, group, expected, group)


def qualified_replay(candidate, config, checkpoint, reference=None):
    # Match the previous low-memory qualification by hash after relocating its archived sources.
    sys.path.insert(0, str(SOURCES))
    import s12_lean_closed_loop as lean

    receipt = read(QUALIFICATION/'lean_closed_loop.json')
    expected_sources = {Path(name).name: value for name, value in receipt['runtime_sources'].items()}
    actual_sources = {Path(name).name: value for name, value in lean.RUNTIME_SOURCES.items()}
    if receipt['exact'] is not True or expected_sources != actual_sources:
        raise ValueError('The qualified S12 runtime changed')
    lean.configure_cpu_replay()
    cfg = lean.SoftConfig(**config['soft_config'])
    arm = 'residual' if config['method'] == 'residual' else 'pure'
    model = candidate/'model.xml'
    env = lean.environment(cfg, arm, config['jitter'], config['physics_workers'], model.read_text())
    if reference is not None:
        if arm != 'residual' or digest(reference) != config['reference_sha256']:
            raise ValueError('The paired S12 reference controls changed')
        with np.load(reference, allow_pickle=False) as packet:
            controls = packet['ctrl'][0]
        if controls.shape != env.reference_ctrl.shape:
            raise ValueError('The paired S12 reference timing changed')
        env.reference_ctrl = lean.jp.asarray(controls, dtype=env.reference_ctrl.dtype)
    layers = lean.load_host_actor(checkpoint)['params']
    kernels = tuple((layers[f'hidden_{i}']['kernel'], layers[f'hidden_{i}']['bias']) for i in range(3))
    return cfg, env, kernels, lean.replay_functions(), lean.RUNTIME_SOURCES


def replay_cases(candidate, config, checkpoint, seeds, expected, previews, reference=None):
    *replay_state, sources = qualified_replay(candidate, config, checkpoint, reference)
    return checked_replay_cases(candidate, config, checkpoint, seeds, expected, previews, replay_state, sources)


def checked_replay_cases(candidate, config, checkpoint, seeds, expected, previews, replay_state, sources):
    cfg, env, kernels, replay = replay_state
    episodes, traces = replay['evaluate'](env, None, kernels, np.asarray(seeds))
    fields = None
    references = {}
    for seed, row, trace, old in zip(seeds, episodes, traces, expected, strict=True):
        scored = replay['enrich_episode'](row, trace, cfg)
        if 'initial_offset_m' in old:
            scored['initial_offset_m'] = trace['offset'][0].tolist()
        if scored != old:
            changed = [key for key in sorted(scored.keys() | old.keys()) if scored.get(key) != old.get(key)]
            raise ValueError(f'S12 scores changed for {seed}: {changed}')
        if seed not in previews:
            continue
        saved = candidate/f'trajectory_{seed}.npz'
        with np.load(saved, allow_pickle=False) as packet:
            if set(packet.files) != set(trace):
                raise ValueError(f'S12 trace fields changed for {seed}')
            for field in packet.files:
                np.testing.assert_array_equal(trace[field], packet[field], err_msg=f'{seed} {field}')
            fields = packet.files
        references[str(seed)] = digest(saved)
    return dict(exact=True, condition=config['condition'], method=config['method'], seeds=seeds, trace_fields=fields,
                comparison_source=str(candidate),
                source_checkpoint_sha256=digest(checkpoint), source_model_sha256=digest(candidate/'model.xml'),
                source_config_sha256=digest(candidate/'evaluation_config.json'),
                source_cases_sha256=digest(candidate/'episodes.json'), source_trajectory_sha256=references,
                runtime_sources=sources, verifier_sha256=digest(Path(__file__)))


def qualify_heldout_batch(folder, case_count=None):
    folder = folder.resolve()
    condition, label, checkpoint_dir, batch_dir, first_case = folder.relative_to(OUTPUT/'heldout').parts
    if batch_dir != 'batches' or not first_case.startswith('seed_'):
        raise ValueError(f'Expected a registered S12 native batch: {folder}')
    start = int(first_case.removeprefix('seed_'))
    study, anchors = frozen_condition(condition)
    population = study['conditions'][condition]['seeds']
    start_index = population.index(start)
    config = read(folder/'evaluation_config.json')
    end_index = start_index+config['eval_count']
    seeds = population[start_index:end_index]
    if len(seeds) != config['eval_count'] or config['physics_workers'] < 1:
        raise ValueError(f'Unregistered S12 native batch size: {folder}')
    run = OUTPUT/'training'/label
    checkpoint = run/checkpoint_dir/'params.pkl'
    expected = check_panel(folder, run, condition, seeds, anchors[start_index:end_index], digest(checkpoint))
    if case_count is not None:
        if not 1 <= case_count <= len(seeds) or case_count % config['physics_workers']:
            raise ValueError('Compare a prefix of complete replay worker groups')
        seeds, expected = seeds[:case_count], expected[:case_count]
    reference = mapping()[0] if label.startswith('recovery_R1_') else None
    return replay_cases(folder, config, checkpoint, seeds, expected, (start,), reference=reference)


def checked_receipt(receipt_path):
    proof = read(receipt_path)
    source = Path(proof['comparison_source']).resolve()
    condition, label, checkpoint_dir, batch_dir, start = source.relative_to(OUTPUT/'heldout').parts
    run = OUTPUT/'training'/label
    checkpoint = run/checkpoint_dir/'params.pkl'
    config_path = source/'evaluation_config.json'
    config = read(config_path)
    study, anchors = frozen_condition(condition)
    seeds = study['conditions'][condition]['seeds']
    if (proof['exact'] is not True or batch_dir != 'batches' or start != f'seed_{seeds[0]}'
            or config['eval_count'] != PANEL_BATCH or config['physics_workers'] != 1 or proof['seeds'][0] != seeds[0]
            or (proof['condition'], proof['method']) != (condition, config['method'])
            or proof['source_checkpoint_sha256'] != digest(checkpoint)
            or proof['source_config_sha256'] != digest(config_path)
            or proof['source_model_sha256'] != digest(source/'model.xml')
            or proof['source_cases_sha256'] != digest(source/'episodes.json')
            or proof['source_trajectory_sha256'][str(seeds[0])] != digest(source/f'trajectory_{seeds[0]}.npz')):
        raise ValueError('S12 parity receipt no longer matches the first batch')
    check_panel(source, run, condition, seeds[:PANEL_BATCH], anchors[:PANEL_BATCH], digest(checkpoint))
    return proof, source, run, config, checkpoint


def commit_qualified_batch(source, destination, run, config, checkpoint, seeds, anchors, replay_state, receipt):
    cfg, env, kernels, replay = replay_state
    episodes, traces = replay['evaluate'](env, None, kernels, np.asarray(seeds))
    rows = [dict(replay['enrich_episode'](episode, trace, cfg), initial_offset_m=trace['offset'][0].tolist())
            for episode, trace in zip(episodes, traces, strict=True)]
    with TemporaryDirectory(prefix='qualified_', dir=destination.parent) as staging:
        temp = Path(staging)/destination.name
        temp.mkdir()
        copyfile(source/'model.xml', temp/'model.xml')
        write(temp/'evaluation_config.json', dict(config, eval_start=seeds[0], eval_count=len(seeds)))
        np.savez_compressed(temp/f'trajectory_{seeds[0]}.npz', **traces[0])
        publish_qualified_batch(temp, destination, run, config['condition'], seeds, anchors,
                                digest(checkpoint), rows, receipt)


def publish_qualified_batch(staged, destination, run, condition, seeds, anchors, weight, rows, receipt):
    write(staged/'episodes.json', rows)
    write(staged/'qualified_runtime.json', receipt)
    write(staged/'summary.json', dict(status='completed', count=len(rows),
          success15=float(np.mean([row['success15'] for row in rows])),
          physical_success15=float(np.mean([row['physical_success15'] for row in rows])),
          hold_sec=float(np.mean([row['best_hold_sec'] for row in rows])),
          strain_max=max(row['max_principal_strain'] for row in rows),
          depth_max=max(row['max_penetration_m'] for row in rows)))
    check_panel(staged, run, condition, seeds, anchors, weight)
    if destination.exists():
        keep_partial(destination)
    staged.rename(destination)
    print(f'Committed S12 qualified batch {destination}', flush=True)


def commit_resumable_preview_batch(source, destination, run, config, checkpoint, seeds, anchors, replay_state, receipt):
    """Commit the scores of each width-one group before evaluating the next seed."""
    cfg, env, kernels, replay = replay_state
    if config['physics_workers'] != 1 or env.native.pool is None or len(env.native.pool.processes) != 1:
        raise ValueError('Resuming the qualified preview requires its registered width-one groups')
    metadata = dict(config, eval_start=seeds[0], eval_count=len(seeds))
    staged = destination.with_name(f'.{destination.name}.working')
    staged.mkdir(exist_ok=True)
    journal = staged/'lean_evaluation_progress.json'
    preview = staged/f'trajectory_{seeds[0]}.npz'
    identity = dict(configuration=metadata, seeds=seeds, qualification=receipt,
                    implementation_sha256=digest(Path(__file__)))
    state = read(journal) if journal.is_file() else dict(identity=identity, rows=[], first_trace_sha256=None)
    rows = state['rows']
    if (state['identity'] != identity or [row['seed'] for row in rows] != seeds[:len(rows)]
            or (rows and digest(preview) != state['first_trace_sha256'])):
        raise ValueError('The S12 preview journal does not match the qualified inputs or stored trace')
    model = source/'model.xml'
    if digest(model) != metadata['model_sha256']:
        raise ValueError('The S12 preview model changed')
    copyfile(model, staged/'model.xml')
    write(staged/'evaluation_config.json', metadata)
    write(journal, state)

    def commit_group(episodes, traces):
        episode, = episodes
        trace, = traces
        if episode['seed'] != seeds[len(rows)]:
            raise ValueError('The S12 preview returned an unexpected test seed')
        row = dict(replay['enrich_episode'](episode, trace, cfg), initial_offset_m=trace['offset'][0].tolist())
        if not rows:
            temporary = preview.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, **trace)
            temporary.replace(preview)
            state['first_trace_sha256'] = digest(preview)
        rows.append(row)
        write(journal, state)
        print(f'S12_LEAN_GROUP_COMMITTED {len(rows)}/{len(seeds)} through seed {row["seed"]}', flush=True)

    if len(rows) < len(seeds):
        evaluator = replay['evaluate']
        code = getsource(evaluator)
        seam = '    return episodes, traces\n'
        if code.count(seam) != 1:
            raise ValueError('The qualified S12 evaluator no longer exposes a unique batch commit point')
        code = code.replace(seam, '        commit_group(episodes, traces)\n'
                                  '        episodes.clear()\n        traces.clear()\n'+seam)
        scope = dict(evaluator.__globals__, commit_group=commit_group)
        exec(compile(code, '<S12 resumable qualified groups>', 'exec'), scope)
        scope[evaluator.__name__](env, None, kernels, np.asarray(seeds[len(rows):]))
    if len(rows) != len(seeds):
        raise ValueError('The qualified S12 preview stopped before completing its frozen population')
    publish_qualified_batch(staged, destination, run, config['condition'], seeds, anchors,
                            digest(checkpoint), rows, receipt)


def finish_qualified_panel(receipt_path, checkpoint_receipt=None, *, replay_state=None):
    proof, source, run, config, checkpoint = checked_receipt(receipt_path)
    resume_groups = replay_state is not None
    first_offset = PANEL_BATCH
    receipt = dict(qualification_sha256=digest(receipt_path), runtime_sources=proof['runtime_sources'])
    if checkpoint_receipt is not None:
        other, _, other_run, other_config, other_checkpoint = checked_receipt(checkpoint_receipt)
        if (other_run != run or other_config['method'] != config['method']
                or other['runtime_sources'] != proof['runtime_sources']):
            raise ValueError('S12 policy and scene qualifications use different runs or runtime')
        checkpoint = other_checkpoint
        config = dict(config, checkpoint=str(checkpoint.resolve()), checkpoint_sha256=digest(checkpoint))
        receipt['checkpoint_qualification_sha256'] = digest(checkpoint_receipt)
        receipt['scope'] = 'scene and policy qualified in separate replays'
        first_offset = 0
    condition = config['condition']
    study, anchors = frozen_condition(condition)
    seeds = study['conditions'][condition]['seeds']
    if len(seeds) != 2*PANEL_BATCH:
        raise ValueError('This qualification applies to a two-batch transfer panel')
    step = int(checkpoint.parent.name.removeprefix('step_'))
    label = run.name
    reference = mapping()[0] if label.startswith('recovery_R1_') else None
    output = OUTPUT/'heldout'/condition/label/checkpoint.parent.name
    with hold_output(output):
        evaluate_panel(run, label, step, condition, seeds, anchors, 1, reference, output, batch_limit=0)
        for offset in range(first_offset, len(seeds), PANEL_BATCH):
            destination = output/'batches'/f'seed_{seeds[offset]}'
            if (destination/'summary.json').is_file():
                continue
            if replay_state is None:
                *replay_state, sources = qualified_replay(source, config, checkpoint, reference)
                if sources != proof['runtime_sources']:
                    raise ValueError('The directly compared S12 runtime changed')
            destination.parent.mkdir(exist_ok=True)
            end = offset+PANEL_BATCH
            if resume_groups:
                commit_resumable_preview_batch(source, destination, run, config, checkpoint,
                                                seeds[offset:end], anchors[offset:end], replay_state, receipt)
            else:
                commit_qualified_batch(source, destination, run, config, checkpoint,
                                       seeds[offset:end], anchors[offset:end], replay_state, receipt)
        evaluate_panel(run, label, step, condition, seeds, anchors, 1, reference, output, batch_limit=0)
    full_study, historical, all_anchors = frozen()
    mapped, costs = mapping()
    audit_heldout(full_study, historical, all_anchors, costs, mapped)


def compare_transferred_first_case(batch, output, *, cpu_only=False):
    condition, label, checkpoint_dir, _, _ = batch.relative_to(OUTPUT/'heldout').parts
    if read(batch/'evaluation_config.json')['condition'] != condition:
        raise ValueError('The candidate condition differs from its registered panel path')
    run = OUTPUT/'training'/label
    compare_first_case(batch, output, run, run/checkpoint_dir/'params.pkl', cpu_only=cpu_only)


def compare_first_case(batch, output, run, checkpoint, *, cpu_only=False, reuse_registered_batch=False):
    registered = read(batch/'evaluation_config.json')
    condition = registered['condition']
    weight = digest(checkpoint)
    study, anchors = frozen_condition(condition)
    seeds = study['conditions'][condition]['seeds']
    first = seeds[0]
    expected = check_panel(batch, run, condition, seeds[:PANEL_BATCH], anchors[:PANEL_BATCH], weight)
    native = output.parent/f'native_{condition}_{run.name}_{checkpoint.parent.name}'
    production = OUTPUT/'heldout'/condition/run.name/checkpoint.parent.name/'batches'/f'seed_{first}'
    observed = None
    if reuse_registered_batch and not (native/'summary.json').is_file() and not (production/'qualified_runtime.json').exists():
        if (production/'summary.json').is_file():
            observed = check_panel(production, run, condition, seeds[:PANEL_BATCH], anchors[:PANEL_BATCH], weight)
        elif (production/EVALUATION_PROGRESS).is_file():
            observed = check_committed_groups(
                production, run, condition, seeds[:PANEL_BATCH], anchors[:PANEL_BATCH], weight)
    if observed:
        native = production
        expected_config = registered
    else:
        if not (native/'summary.json').is_file():
            mapped = mapping()[0] if run.name.startswith('recovery_R1_') else None
            entry('evaluate', ('--run', run, '--checkpoint', checkpoint, '--condition', condition,
                               '--eval-start', first, '--eval-count', 1, '--physics-workers', 1, '--output', native),
                  mapped, resumable_evaluation=True, cpu_only=cpu_only)
        observed = check_panel(native, run, condition, seeds[:1], anchors[:1], weight)
        expected_config = dict(registered, eval_count=1)
    if observed[:1] != expected[:1] or read(native/'evaluation_config.json') != expected_config:
        raise ValueError('The transferred first case differs from the native replay')
    preview = f'trajectory_{first}.npz'
    with np.load(native/preview, allow_pickle=False) as a, np.load(batch/preview, allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError('The native and transferred trace fields differ')
        for name in a.files:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)
        fields = a.files
    receipt = dict(exact=True, seed=first, condition=condition, checkpoint_sha256=weight,
                   native_trace_sha256=digest(native/preview), lean_trace_sha256=digest(batch/preview),
                   trace_fields=fields)
    if native == production:
        receipt['native_batch'] = str(native)
    write(output, receipt)
    print(f'Exact native S12 confirmation at {condition} / {run.name} / {checkpoint.parent.name}', flush=True)


def finish_from_native_batch(output, run, config, checkpoint, seeds, anchors, replay_state, sources):
    native = OUTPUT/'heldout'/config['condition']/run.name/checkpoint.parent.name/'batches'/f'seed_{seeds[0]}'
    if not (native/'summary.json').is_file() or (native/'qualified_runtime.json').exists():
        return False
    if read(native/'evaluation_config.json') != dict(config, eval_start=seeds[0], eval_count=PANEL_BATCH):
        raise ValueError('The first native batch uses a different scene or policy')
    expected = check_panel(native, run, config['condition'], seeds[:PANEL_BATCH],
                           anchors[:PANEL_BATCH], digest(checkpoint))
    proof = checked_replay_cases(native, config, checkpoint, seeds[:1], expected[:1], seeds[:1],
                                  replay_state, sources)
    receipt = output/'native_first_batch_exact.json'
    output.mkdir(parents=True, exist_ok=True)
    write(receipt, proof)
    print(f"Exact S12 {config['condition']} / {run.name} native first case {seeds[0]}", flush=True)
    finish_qualified_panel(receipt, replay_state=replay_state)
    return True


def preview_policy_transfer(scene_receipt, policy_receipt, output, *, residual=False):
    """Stage a new scene/policy combination for a direct native comparison."""
    scene_proof, scene, scene_run, scene_config, _ = checked_receipt(scene_receipt)
    policy_proof, _, run, policy_config, checkpoint = checked_receipt(policy_receipt)
    if output.resolve().is_relative_to(OUTPUT/'heldout'):
        raise ValueError('A preview requiring native parity belongs outside the official panel tree')
    action_methods = {'ppo', 'guided'}
    model_contract = ('model_sha256', 'task_sha256', 'actor_dim', 'critic_dim')
    scene_training = read(scene_run/'run_config.json')
    policy_training = read(run/'run_config.json')
    if (scene_proof['runtime_sources'] != policy_proof['runtime_sources']
            or any(scene_training[key] != policy_training[key] for key in model_contract)):
        raise ValueError('The scene and policy must use the same qualified model and observation interface')
    if residual:
        if policy_config['method'] != 'residual' or not run.name.startswith(('residual_', 'recovery_R1_')):
            raise ValueError('Residual preview requires a registered residual training arm')
    elif (not {scene_config['method'], policy_config['method']} <= action_methods
            or scene_training['reference_sha256'] != policy_training['reference_sha256']):
        raise ValueError('Absolute preview requires the same qualified absolute-action interface')
    condition = scene_config['condition']
    study, anchors = frozen_condition(condition)
    seeds = study['conditions'][condition]['seeds']
    if len(seeds) not in (PANEL_BATCH, 2*PANEL_BATCH):
        raise ValueError('Expected a registered one- or two-batch transfer panel')
    physical_keys = ('condition', 'model_sha256', 'soft_config', 'jitter', 'changes')
    config = dict(policy_config, **{key: scene_config[key] for key in physical_keys})
    reference = mapping()[0] if residual and run.name.startswith('recovery_R1_') else None
    binding = dict(scene_qualification_sha256=digest(scene_receipt), policy_qualification_sha256=digest(policy_receipt),
                   runtime_sources=scene_proof['runtime_sources'], native_combination_verified=False)
    output.mkdir(parents=True, exist_ok=True)
    with hold_output(output):
        manifest = output/'preview_protocol.json'
        expected = dict(binding, config=config, seeds=seeds)
        if manifest.is_file() and read(manifest) != expected:
            raise ValueError('The preview protocol has changed')
        write(manifest, expected)
        *replay_state, sources = qualified_replay(scene, config, checkpoint, reference)
        if sources != binding['runtime_sources']:
            raise ValueError('The preview runtime differs from its qualifications')
        if (residual and len(seeds) == 2*PANEL_BATCH
                and finish_from_native_batch(output, run, config, checkpoint, seeds, anchors, replay_state, sources)):
            return
        for offset in range(0, len(seeds), PANEL_BATCH):
            batch = output/f'seed_{seeds[offset]}'
            end = offset+PANEL_BATCH
            if (batch/'summary.json').is_file():
                check_panel(batch, run, condition, seeds[offset:end], anchors[offset:end], digest(checkpoint))
                continue
            commit_resumable_preview_batch(scene, batch, run, config, checkpoint,
                                            seeds[offset:end], anchors[offset:end], replay_state, binding)
    print(f'S12 preview saved for native validation in {output}', flush=True)


def finish_policy_preview(preview):
    """Verify the exact new combination and publish its complete registered panel."""
    manifest = read(preview/'preview_protocol.json')
    config = manifest['config']
    run = Path(config['source_run']).resolve()
    checkpoint = Path(config['checkpoint']).resolve()
    if (run.parent != OUTPUT/'training' or checkpoint.parent.parent != run
            or manifest['native_combination_verified'] is not False):
        raise ValueError('Expected a staged S12 preview from a registered training run')
    condition = config['condition']
    study, anchors = frozen_condition(condition)
    seeds = study['conditions'][condition]['seeds']
    if seeds != manifest['seeds'] or len(seeds) not in (PANEL_BATCH, 2*PANEL_BATCH):
        raise ValueError('The staged panel must contain the entire registered population')
    weight = digest(checkpoint)
    qualification = preview/'native_exact_preview.json'
    batches = []
    for offset in range(0, len(seeds), PANEL_BATCH):
        batch = preview/f'seed_{seeds[offset]}'
        batch_seeds, reset = seeds[offset:offset+PANEL_BATCH], anchors[offset:offset+PANEL_BATCH]
        rows = check_panel(batch, run, condition, batch_seeds, reset, weight)
        binding = read(batch/'qualified_runtime.json')
        if (binding != {key: value for key, value in manifest.items() if key not in ('config', 'seeds')}
                or read(batch/'evaluation_config.json') != dict(config, eval_start=batch_seeds[0], eval_count=len(batch_seeds))):
            raise ValueError('A staged S12 batch differs from the bound input configuration')
        batches.append((batch, batch_seeds, reset, rows, binding))
    compare_first_case(batches[0][0], qualification, run, checkpoint, cpu_only=True, reuse_registered_batch=True)

    step = int(checkpoint.parent.name.removeprefix('step_'))
    output = OUTPUT/'heldout'/condition/run.name/checkpoint.parent.name
    reference = mapping()[0] if run.name.startswith('recovery_R1_') else None
    with hold_output(output):
        evaluate_panel(run, run.name, step, condition, seeds, anchors, 1, reference, output, batch_limit=0)
        for batch, batch_seeds, reset, rows, binding in batches:
            destination = output/'batches'/batch.name
            if (destination/'summary.json').is_file():
                if check_panel(destination, run, condition, batch_seeds, reset, weight) != rows:
                    raise ValueError('The staged scores differ from an existing native batch')
                continue
            destination.parent.mkdir(exist_ok=True)
            with TemporaryDirectory(prefix='qualified_', dir=destination.parent) as temp:
                staged = Path(temp)/batch.name
                copytree(batch, staged)
                write(staged/'qualified_runtime.json', dict(binding, native_combination_verified=True,
                           native_confirmation_sha256=digest(qualification)))
                if destination.exists():
                    keep_partial(destination)
                staged.rename(destination)
        evaluate_panel(run, run.name, step, condition, seeds, anchors, 1, reference, output, batch_limit=0)
    full_study, historical, all_anchors = frozen()
    mapped, costs = mapping()
    audit_heldout(full_study, historical, all_anchors, costs, mapped)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--condition', choices=('position5mm', 'soft5kpa', 'stiff20kpa', 'fine'))
    parser.add_argument('--method', choices=('ppo', 'guided', 'residual'))
    parser.add_argument('--heldout-batch', type=Path, help='Existing registered S19 CPU replay batch')
    parser.add_argument('--case-count', type=int, help='Compare this many initial cases in the held-out batch')
    parser.add_argument('--baseline', type=Path,
                        help='Registered CPU baseline replay directory, created if incomplete')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--finish-qualified-panel', type=Path, help='Complete the next batch with this parity receipt')
    parser.add_argument('--transfer-qualified-checkpoint', nargs=2, type=Path,
                        metavar=('SCENE_RECEIPT', 'CHECKPOINT_RECEIPT'))
    parser.add_argument('--native-confirmation', type=Path, metavar='HELDOUT_BATCH')
    parser.add_argument('--absolute-policy-preview', nargs=2, type=Path,
                        metavar=('SCENE_RECEIPT', 'POLICY_RECEIPT'))
    parser.add_argument('--residual-policy-preview', nargs=2, type=Path,
                        metavar=('SCENE_RECEIPT', 'POLICY_RECEIPT'))
    parser.add_argument('--finish-policy-preview', '--finish-absolute-policy-preview', type=Path,
                        metavar='PREVIEW_DIRECTORY')
    args = parser.parse_args()
    if args.finish_policy_preview is not None:
        if any(x is not None for x in (args.condition, args.method, args.heldout_batch, args.case_count,
                args.baseline, args.output, args.finish_qualified_panel, args.transfer_qualified_checkpoint,
                args.native_confirmation, args.absolute_policy_preview, args.residual_policy_preview)):
            parser.error('Select the staged preview directory on its own')
        finish_policy_preview(args.finish_policy_preview.resolve())
        return
    if args.absolute_policy_preview is not None or args.residual_policy_preview is not None:
        if args.output is None or any(x is not None for x in (
                args.condition, args.method, args.heldout_batch, args.case_count, args.baseline,
                args.finish_qualified_panel, args.transfer_qualified_checkpoint, args.native_confirmation)):
            parser.error('Select the two qualified inputs and a preview output directory')
        if args.absolute_policy_preview is not None and args.residual_policy_preview is not None:
            parser.error('Select one action interface')
        preview_policy_transfer(*(args.absolute_policy_preview or args.residual_policy_preview), args.output,
                                residual=args.residual_policy_preview is not None)
        return
    if args.native_confirmation is not None:
        if args.output is None or any(x is not None for x in (
                args.condition, args.method, args.heldout_batch, args.case_count, args.baseline,
                args.finish_qualified_panel, args.transfer_qualified_checkpoint)):
            parser.error('Select a transferred batch and an output for the CPU confirmation')
        compare_transferred_first_case(args.native_confirmation.resolve(), args.output, cpu_only=True)
        return
    if args.finish_qualified_panel is not None or args.transfer_qualified_checkpoint is not None:
        if any(x is not None for x in (args.condition, args.method, args.heldout_batch,
                                      args.case_count, args.baseline, args.output)):
            parser.error('Select the qualified receipt on its own')
        if args.finish_qualified_panel is not None and args.transfer_qualified_checkpoint is not None:
            parser.error('Select one qualified replay mode')
        finish_qualified_panel(*(args.transfer_qualified_checkpoint or [args.finish_qualified_panel]))
        return
    if args.output is None:
        parser.error('The qualification requires --output')
    if args.heldout_batch is not None:
        if args.condition or args.method or args.baseline:
            parser.error('Select the existing held-out batch on its own')
        report = qualify_heldout_batch(args.heldout_batch, args.case_count)
    else:
        if not (args.condition and args.method) or args.case_count is not None:
            parser.error('A historical replay requires its condition and method')
        report = qualify(args.condition, args.method, args.baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, report)
    print(f"Exact S12 {report['condition']} / {report['method']} group {report['seeds']}", flush=True)


if __name__ == '__main__':
    main()
