"""Rebuild S09 feedback demonstrations and their supervised controls per mapping."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
from unittest.mock import patch

import numpy as np

from analyze_s09_feedback_perturbation import paired_rows
from analyze_s09_recovery_experts import equal_tree
import collect_s09_recovery_demo as early_collection
import collect_s09_ranked_recovery as ranked_collection
import collect_s09_student_corrections as correction
import probe_s09_feedback_perturbation as perturbation
import probe_s09_teacher_ranking as teacher_ranking
import run_s09_bc_repair as repair
import run_s09_feedback_adapter_bc as adapter_bc
import run_s09_recovery_bc as recovery_bc
import run_s09_recovery_expert_bc as expert_bc
import run_s09_recovery_window_bc as window_bc
from report_s19_cube import paired
from report_s19_pose import verify_episodes
from run_s19_guidance_history import digest, read, save
from run_s19_s09_feedback_teacher import DEMONSTRATIONS, DEMOS, HISTORY, I27, OUTPUT, PHASE, ROOT, TIMING, run_stage
from run_s19_s09_feedback_gain import GAIN, replay as run_feedback_gain
from run_s19_s09_specialist_history import FEEDBACK_PPO, OPTION_KEYS, OUTPUT as SPECIALISTS
from run_s19_s09_learned_residual_history import FEEDBACK_RESIDUAL, OUTPUT as RESIDUALS
from run_s19_s09_optimizer_history import development
from run_s19_s09_teacher_takeover import ADAPTER, TAKEOVER, replay as run_takeover
from s19_ppo_resume import instrument


EARLY = 'D36_early_recovery_dataset'
FEEDBACK = 'B07_feedback_early_recovery'
PHASE_ONLY = 'B08_phase_early_recovery'
CORRECT = 'D38_student_correction_round'
NEW_DATA = 'B10_feedback_student_corrections'
OLD_DATA = 'B11_feedback_continue_control'
DISTURBANCE = 'D39_feedback_perturbation'
SHORTLIST = 'D43_teacher_ranking'
RANK = 'D44_teacher_full_pool'
RANKED = 'D45_ranked_recovery_dataset'
LONG_DATA = 'B12_feedback_ranked_recovery'
SHORT_DATA = 'B13_feedback_ranked_control'
EXPERTS = 'B15_feedback_recovery_experts'
WINDOW = 'B14_feedback_recovery_window'
STUDENTS = (FEEDBACK, PHASE_ONLY, OLD_DATA, NEW_DATA, SHORT_DATA, LONG_DATA, WINDOW, EXPERTS, ADAPTER)
STAGES = (EARLY, FEEDBACK, PHASE_ONLY, CORRECT, OLD_DATA, NEW_DATA, SHORTLIST, RANK, RANKED, SHORT_DATA, LONG_DATA, EXPERTS,
          ADAPTER, WINDOW, TAKEOVER, GAIN, DISTURBANCE)


def diagnostic_cases(folder, policies, available_seeds):
    summary = read(folder/'summary.json')
    rows = read(folder/'results.json')
    expected = set(product(policies, available_seeds, [name for name, _ in perturbation.IMPULSES], (False, True)))
    observed = {(row['run'], row['seed'], row['impulse'], row['replay']) for row in rows}
    if (summary['status'] != 'completed' or summary['smoke'] or summary['policy_updates']
            or len(rows) != len(expected) or observed != expected or summary['cases'] != len(rows)
            or sum(row['native_steps'] for row in rows) != summary['suffix_control_steps']
            or summary['suffix_native_validation_steps'] != summary['suffix_control_steps']):
        raise ValueError(f'Incomplete fixed-state disturbance grid at {folder}')
    for row in rows:
        mode = 'replay' if row['replay'] else 'feedback'
        trace = folder/row['run']/f"seed{row['seed']}_{row['impulse']}_{mode}.npz"
        if (row['checkpoint_sha256'] != policies[row['run']] or row['trace_sha256'] != digest(trace)
                or not 0 <= row['max_qpos_error'] < 3e-6 or not 0 <= row['max_qvel_error'] < 1e-4
                or row['released_rope_force_n']):
            raise ValueError(f'Invalid fixed-state verification at {trace}')
    return rows


def historical_disturbance():
    folder = HISTORY/DISTURBANCE
    protocol = read(folder/'protocol.json')
    model = perturbation.ROOT/'artifacts/orca_benchmark_suite/S09/inputs/model.xml'
    run_source = Path(perturbation.__file__)
    policies = {I27.parents[1].name: I27, **{
        job: HISTORY/job/'step_000000000/params.pkl' for job in (FEEDBACK, OLD_DATA, NEW_DATA)}}
    if (protocol['seeds'] != list(perturbation.SEEDS)
            or protocol['impulses'] != [[name, list(delta)] for name, delta in perturbation.IMPULSES]
            or (protocol['prefix_steps'], protocol['suffix_steps']) != (40, 760)
            or protocol['validation_or_test_used'] or protocol['policy_updates']
            or protocol['prefix_checkpoint_sha256'] != digest(I27)
            or protocol['source_sha256'] != digest(folder/'sources'/run_source.name)
            or protocol['model_sha256'] != digest(model)
            or protocol['reference_sha256'] != digest(model.parent/'reference.npz')
            or any(digest(run_source.with_name(name)) != digest(folder/'sources'/name)
                   for name in ('orca_s09_env.py', 'orca_native_physics.py', 's09_suspension.py'))):
        raise ValueError('The archived D39 protocol has changed')
    rows = diagnostic_cases(folder, {name: digest(path) for name, path in policies.items()}, perturbation.SEEDS)
    for seed in perturbation.SEEDS:
        with np.load(folder/f'prefix_seed{seed}.npz', allow_pickle=False) as trace:
            if not trace['active'].all() or not trace['alive'].all() or len(trace['alive']) != 40:
                raise ValueError(f'The archived D39 common prefix did not survive for seed {seed}')
    return dict(historical_protocol_sha256=digest(folder/'protocol.json'), archive_cases=len(rows),
                seeds=protocol['seeds'], archive_perturbation_pairs=len(paired_rows(rows)))


def historical_window():
    source = HISTORY/WINDOW
    record = read(source/'recovery_window_config.json')
    config = read(source/'run_config.json')
    control = read(HISTORY/LONG_DATA/'run_config.json')
    dataset = HISTORY/RANKED/'trajectories.npz'
    split = read(dataset.with_name('summary.json'))
    script = Path(window_bc.__file__)
    if (Path(config['dataset']) != dataset or config['dataset_sha256'] != digest(dataset)
            or record['dataset_sha256'] != config['dataset_sha256'] or record['source_sha256'] != digest(script)
            or config['sources'][script.name] != record['source_sha256']
            or any(config[key] != control[key] for key in ('dataset_sha256', 'env_config', *OPTION_KEYS))
            or (record['recovery_samples_per_batch'], record['total_batch'], record['early_samples'],
                record['late_samples'], record['recovery_window_steps'], record['ppo_steps'], record['policy_updates'])
               != (16, 256, 128, 128, [40, 80], 0, 4000)):
        raise ValueError('The archived key-window BC no longer matches its ordinary ranked-data control')
    with np.load(dataset, allow_pickle=False) as archive:
        idx, late = window_bc.window_indices(archive['active'], split['original_train_episodes'],
                                             split['new_train_episodes'])
    if len(idx) != record['recovery_window_frames'] or late != record['late_frames']:
        raise ValueError('The archived recovery window uses different valid observations')
    return record


def check_adapter(parent, output):
    expanded = expert_bc.experts.expand_parameters(pickle.loads(parent.read_bytes()))
    after = pickle.loads((output/'step_000000000/params.pkl').read_bytes())
    observed = adapter_bc.verify_frozen(expanded[1], after[1])
    for index in (0, 2):
        equal_tree(expanded[index], after[index])
    adapter = read(output/'feedback_adapter_config.json')
    if (adapter['status'] != 'verified_parameter_scope' or adapter['changed_parameters'] != observed
            or adapter['bc_updates'] != 4000 or adapter['ppo_steps']
            or adapter['source_sha256'] != digest(Path(adapter_bc.__file__))
            or not adapter['old_connections_frozen'] or not adapter['critic_normalizer_unchanged']):
        raise ValueError(f'The trained adapter altered frozen parameters at {output}')
    return adapter


def historical_adapter():
    folder = HISTORY/ADAPTER
    control = HISTORY/EXPERTS
    first, second = (read(run/'run_config.json') for run in (control, folder))
    if (any(first[key] != second[key] for key in (*OPTION_KEYS, 'model_sha256', 'policy_architecture', 'dataset_sha256'))
            or read(control/'recovery_bc_config.json') != read(folder/'recovery_bc_config.json')):
        raise ValueError('The historical adapter does not share B15 data and budget')
    result = check_adapter(I27, folder)
    if result['changed_parameters'] != 63744:
        raise ValueError('The historical number of trainable feedback parameters changed')
    return result


def run_disturbance(arm, output, plan):
    binding = historical_disturbance()
    prefix = PHASE/arm/'s13102/bc'
    identity = read(prefix/'s19_protocol.json')
    if identity['arm'] != arm or identity['stage'] != 'bc' or identity['seed'] != 13102:
        raise ValueError(f'Unexpected phase BC for D39 at {prefix}')
    policies = {I27.parents[1].name: prefix}
    for job in (FEEDBACK, OLD_DATA, NEW_DATA):
        run = OUTPUT/arm/job
        if job == NEW_DATA and not read(OUTPUT/arm/CORRECT/'summary.json')['accepted']:
            continue
        if read(run/'data_binding.json')['arm'] != arm:
            raise ValueError(f'Unexpected feedback BC lineage at {run}')
        policies[job] = run
    perturbation.run_diagnostic(output, policies, allow_failed_prefix=True, training_seeds=plan['eligible_seeds'])
    checks = read(output/'summary.json')['prefix_checks']
    protocol = read(output/'protocol.json')
    if set(map(int, checks)) != set(perturbation.SEEDS) or protocol['seeds'] != binding['seeds']:
        raise ValueError(f'The D39 diagnostic changed its four training initial states at {output}')
    available = [int(seed) for seed, item in checks.items() if item['survived']]
    weights = {name: digest(run/'step_000000000/params.pkl') for name, run in policies.items()}
    if protocol['prefix_checkpoint_sha256'] != weights[next(iter(policies))]:
        raise ValueError(f'The D39 diagnostic detached from its common BC prefix at {output}')
    rows = diagnostic_cases(output, weights, available)
    pairs = paired_rows(rows)
    by_policy = {name: [row for row in pairs if row['run'] == name and row['nominal_full_horizon']]
                 for name in policies}
    save(output/'data_binding.json', dict(binding, arm=arm, policies=weights, completed_prefixes=available,
         failed_prefixes=[seed for seed in binding['seeds'] if seed not in available],
         unavailable_policies=[NEW_DATA] if NEW_DATA not in policies else [], suffix_cases=len(rows),
         full_nominal={name: dict(pairs=len(pairs), feedback=sum(p['feedback_success'] for p in pairs),
                         replay=sum(p['replay_success'] for p in pairs)) for name, pairs in by_policy.items()}))


def report_disturbance():
    reports, cases = {}, {}
    for arm in ('original', 'recovery'):
        path = OUTPUT/arm/DISTURBANCE
        if not (path/'data_binding.json').is_file():
            continue
        reports[arm] = read(path/'data_binding.json')
        cases[arm] = {(row['run'], row['seed'], row['impulse']): row
                      for row in paired_rows(read(path/'results.json')) if row['nominal_full_horizon']}
    effects = {}
    if len(cases) == 2:
        original, recovery = cases['original'], cases['recovery']
        for key in sorted(original.keys() & recovery.keys()):
            policy, seed, impulse = key
            contrast = {arm: int(values[key]['feedback_success'])-int(values[key]['replay_success'])
                        for arm, values in cases.items()}
            effects.setdefault(policy, []).append(dict(seed=seed, impulse=impulse, **contrast,
                                                       recovery_minus_original=contrast['recovery']-contrast['original']))
    save(OUTPUT/'feedback_disturbance_progress.json', dict(arms=reports, common_full_nominal_pairs=effects))


def corrected_base(root):
    return root/CORRECT if (root/CORRECT/'trajectories.npz').is_file() else root/EARLY


def copied_base(source, output):
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source/'trajectories.npz', output/'trajectories.npz')
    manifest = read(source/'dataset_manifest.json')
    manifest.setdefault('original_dataset_sha256', manifest['dataset_sha256'])
    manifest.setdefault('additional_simulated_recovery_episodes', 0)
    save(output/'dataset_manifest.json', dict(manifest, original_validation_preserved=True, new_human_videos=0))


def verify_data(source, output, plan, *, mask_prefix=0):
    left = read(source/'dataset_manifest.json')
    right = read(output/'dataset_manifest.json')
    before, after = left['train_episodes'], right['train_episodes']
    added = right['seeds'][before:after]
    if (after < before or right['seeds'][:before] != left['seeds'][:before]
            or right['seeds'][after:] != left['seeds'][before:]
            or set(added).difference(plan['eligible_seeds']) or set(added) & set(plan['original_validation_seeds'])
            or digest(output/'trajectories.npz') != right['dataset_sha256']):
        raise ValueError(f'Recovery labels changed the original demonstration partition at {output}')
    with (np.load(source/'trajectories.npz', allow_pickle=False) as old,
          np.load(output/'trajectories.npz', allow_pickle=False) as new):
        for key in ('obs', 'action', 'active'):
            np.testing.assert_array_equal(new[key][:before], old[key][:before])
            np.testing.assert_array_equal(new[key][after:], old[key][before:])
        if mask_prefix and np.any(new['active'][before:after, :mask_prefix]):
            raise ValueError(f'The student-controlled prefix leaked into BC labels at {output}')
    return added


def collect_early(arm, output, plan):
    base = DEMOS/'matched'/arm
    source = read(base/'dataset_manifest.json')
    teacher = OUTPUT/arm/TIMING/'prefix_040/teacher'
    if (source['dataset_sha256'] != read(DEMOS/'coverage.json')['matched_dataset_sha256'][arm]
            or source['dataset_sha256'] != digest(base/'trajectories.npz')):
        raise ValueError(f'The base data does not use the common demonstration split at {base}')
    candidates = read(teacher/'results.json') if (teacher/'results.json').is_file() else []
    if any(row['selected_offset']['success30'] for row in candidates):
        entry, _ = instrument(early_collection.main, (
            ('source = ROOT/"artifacts/orca_benchmark_suite/S09/demonstrations"', 'source = base_dataset'),
            ('assert digest(source/"trajectories.npz") == origin["dataset_sha256"] == manifest["dataset_sha256"]',
             'assert digest(source/"trajectories.npz") == manifest["dataset_sha256"]\n'
             '    assert origin["dataset_sha256"] == frozen_demonstration_sha256'),
            ('assert cases and all(r["seed"] in manifest["seeds"][:split] for r in cases)',
             'assert cases and all(r["seed"] in eligible for r in cases)'),
        ), base_dataset=base, eligible=set(plan['eligible_seeds']),
            frozen_demonstration_sha256=digest(DEMONSTRATIONS/'trajectories.npz'))
        with patch.object(sys, 'argv', [sys.argv[0], '--teacher', str(teacher), '--output', str(output)]):
            entry()
    if not (output/'trajectories.npz').is_file():
        copied_base(base, output)
        if not (output/'summary.json').is_file():
            save(output/'summary.json', dict(status='completed', teacher_success_candidates=0, canonical_successes=0, policy_updates=0))
    added = verify_data(base, output, plan)
    if len(added) != read(output/'summary.json')['canonical_successes']:
        raise ValueError('The committed early feedback dataset differs from canonical label collection')
    save(output/'data_binding.json', dict(arm=arm, added_seeds=added, original_training=source['train_episodes'],
                                         source_sha256=source['dataset_sha256'],
                                         dataset_sha256=digest(output/'trajectories.npz')))


def train_bc(arm, output, job):
    source = HISTORY/job
    cfg = read(source/'run_config.json')
    setup = read(source/'recovery_bc_config.json')
    followup = job in (OLD_DATA, NEW_DATA)
    root = OUTPUT/arm
    dataset = root/EARLY
    if job in (NEW_DATA, SHORT_DATA):
        dataset = corrected_base(root)
    if job in (LONG_DATA, WINDOW, EXPERTS, ADAPTER):
        dataset = root/RANKED
    data = dataset/'trajectories.npz'
    parent = (root/FEEDBACK if followup else PHASE/arm/'s13102/bc')/'step_000000000/params.pkl'
    old_parent = HISTORY/FEEDBACK/'step_000000000/params.pkl' if followup else I27
    if (cfg['steps'] or cfg['method'] != 'guided' or cfg['bc_updates'] != 4000
            or setup['source_checkpoint_sha256'] != digest(old_parent) or setup['phase_only'] != (job == PHASE_ONLY)
            or (followup and not setup['feedback_source_allowed'])
            or cfg['dataset_sha256'] != digest(Path(cfg['dataset']))):
        raise ValueError(f'Unexpected historical supervised recipe at {source}')
    archive = source/'sources/run_s09_recovery_bc.py'
    if cfg['sources'][archive.name] != digest(archive):
        raise ValueError(f'Historical BC wrapper changed at {source}')
    scope = dict(__name__='s09_archived_recovery_bc', __file__=str(archive))
    exec(compile(archive.read_text(), str(archive), 'exec'), scope)
    redirected, _ = instrument(repair.main, (
        ('root = runner.ROOT / "artifacts/orca_benchmark_suite/S09/bc_repair"', 'root = destination'),
    ), destination=OUTPUT)
    options = ['--bc-source', str(parent), '--bc-learning-rate', str(setup['bc_learning_rate']),
               '--method', 'guided', '--input', cfg['input'], '--allow-cpu', '--dataset', str(data), '--output', str(output)]
    if setup['phase_only']:
        options.append('--phase-only')
    if followup:
        options.append('--feedback-source')
    for key in OPTION_KEYS:
        options.extend(('--'+key.replace('_', '-'), str(cfg[key])))
    entry = scope['main']
    if job in (EXPERTS, ADAPTER):
        wrapper = Path(expert_bc.__file__)
        if cfg['sources'][wrapper.name] != digest(wrapper):
            raise ValueError('The historical six-expert BC wrapper changed')
        entry = expert_bc.main
    if job == ADAPTER:
        source_file = Path(adapter_bc.__file__)
        if cfg['sources'][source_file.name] != digest(source_file):
            raise ValueError('The historical adapter optimizer changed')
        entry = adapter_bc.main
    if job == WINDOW:
        options.extend(('--recovery-samples', str(historical_window()['recovery_samples_per_batch'])))
        entry = window_bc.main
    with (patch.object(repair, 'main', redirected), patch.object(recovery_bc, 'main', scope['main']),
          patch.object(sys, 'argv', [sys.argv[0], *options])):
        entry()
    measured = read(output/'recovery_bc_config.json')
    actual = read(output/'run_config.json')
    if (measured['source_checkpoint_sha256'] != digest(parent) or actual['dataset_sha256'] != digest(data)
            or actual['backend'] != 'cpu' or read(output/'summary.json')['final_step']
            or actual.get('policy_architecture') != cfg.get('policy_architecture')
            or any(actual[key] != cfg[key] for key in (*OPTION_KEYS, 'env_config', 'model_sha256'))):
        raise ValueError(f'Feedback BC differs from the historical optimization recipe at {output}')
    if job == WINDOW:
        window = read(output/'recovery_window_config.json')
        control = read(root/LONG_DATA/'run_config.json')
        if (window['dataset_sha256'] != control['dataset_sha256'] or window['dataset_sha256'] != digest(data)
                or window['recovery_samples_per_batch'] != 16 or window['policy_updates'] != 4000
                or window['ppo_steps'] or window['recovery_window_steps'] != [40, 80]):
            raise ValueError(f'Key-window BC and ordinary ranked BC do not share a matched budget at {output}')
    if job == ADAPTER:
        control = read(root/EXPERTS/'data_binding.json')
        if control['dataset_sha256'] != digest(data) or control['parent_sha256'] != digest(parent):
            raise ValueError(f'B16 no longer shares the frozen base and labels with B15 at {output}')
        check_adapter(parent, output)
    save(output/'data_binding.json', dict(arm=arm, historical_config_sha256=digest(source/'run_config.json'),
         parent_sha256=digest(parent), dataset_sha256=digest(data), phase_only=setup['phase_only']))


def collect_corrections(arm, output, plan):
    root = OUTPUT/arm
    base = root/EARLY
    settings = read(HISTORY/CORRECT/'protocol.json')
    if (settings['source_sha256'] != digest(Path(correction.__file__))
            or settings['training_seeds'] != plan['eligible_seeds']):
        raise ValueError('The original student-feedback query recipe changed')
    entry, _ = instrument(correction.main, (
        ('assert set(seeds).issubset(meta["seeds"][:split])',
         'assert seeds == eligible and not set(seeds) & set(meta["seeds"][split:])'),
    ), eligible=plan['eligible_seeds'])
    argv = [sys.argv[0], '--student', str(root/FEEDBACK/'step_000000000/params.pkl'),
            '--nominal', str(PHASE/arm/'s13102/bc/step_000000000/params.pkl'),
            '--dataset', str(base/'trajectories.npz'), '--output', str(output)]
    with patch.object(sys, 'argv', argv):
        entry()
    summary = read(output/'summary.json')
    if summary['accepted']:
        added = verify_data(base, output, plan, mask_prefix=40)
        if len(added) != summary['accepted']:
            raise ValueError('The student correction counts differ from the committed labels')
    else:
        added = []
    save(output/'data_binding.json', dict(arm=arm, added_seeds=added, query_seeds=read(output/'queries.json'),
                                         dataset_parent_sha256=digest(base/'trajectories.npz')))


def ranking_archive():
    result = {}
    source = HISTORY/CORRECT
    protocols = {stage: read(HISTORY/stage/'protocol.json') for stage in (SHORTLIST, RANK)}
    short = read(HISTORY/SHORTLIST/'results.json')
    full_budget = len(protocols[RANK]['training_seeds'])
    if (protocols[SHORTLIST]['training_seeds'] != read(source/'queries.json') or full_budget != 2
            or protocols[RANK]['training_seeds'] != failed_ranking_seeds(short, full_budget)
            or protocols[RANK]['candidate_count_requested'] != 161):
        raise ValueError('The archived D43/D44 cascade uses a different search cohort or budget')
    for stage, protocol in protocols.items():
        folder = HISTORY/stage
        summary = read(folder/'summary.json')
        evidence = read(folder/'report/evidence.json')
        rows = read(folder/'results.json')
        probe_source = Path(teacher_ranking.__file__)
        if (Path(protocol['origin']) != source or protocol['origin_sha256'] != digest(source/'protocol.json')
                or not protocol['no_new_search'] or protocol['policy_updates'] or protocol['smoke']
                or (protocol['short_horizon_steps'], protocol['long_horizon_steps']) != (160, 760)
                or protocol['training_seeds'] != [row['seed'] for row in rows]
                or summary['cases'] != len(rows) or summary['new_search_evaluations']
                or summary['source_sha256'] != digest(folder/'sources'/probe_source.name)
                or evidence['status'] != 'verified' or evidence['summary_sha256'] != digest(folder/'summary.json')
                or evidence['results_sha256'] != digest(folder/'results.json') or summary['costs'] != evidence['costs']
                or any(digest(folder/name) != sha for name, sha in evidence['trace_hashes'].items())):
            raise ValueError(f'Archived teacher-ranking evidence changed at {folder}')
        if stage == RANK and digest(probe_source) != summary['source_sha256']:
            raise ValueError('Current ranking code differs from the audited full-pool experiment')
        top = protocol.get('candidate_count_requested', 8)
        for row in rows:
            expected = teacher_ranking.shortlist(read(source/f"seed{row['seed']}/search.json"), top)
            candidates = read(folder/f"seed{row['seed']}/candidates.json")
            if row['candidates'] != len(expected) or [case['index'] for case in candidates] != expected:
                raise ValueError(f'Archived candidate pool changed for {row["seed"]} at {folder}')
        result[stage] = dict(candidate_count_requested=top, selections=protocol['training_seeds'],
                             cases=len(rows), candidate_count=sum(row['candidates'] for row in rows),
                             short_successes=summary['short_successes'], long_successes=summary['long_successes'],
                             canonical_successes=summary['canonical_successes'], costs=summary['costs'],
                             historical_protocol_sha256=digest(folder/'protocol.json'))
    return result


def failed_ranking_seeds(rows, budget):
    return [row['seed'] for row in rows if not (row['short_success'] or row['long_success'])][:budget]


def rank_corrections(arm, output, stage, plan):
    root = OUTPUT/arm
    origin = root/CORRECT
    queries = read(origin/'queries.json')
    original = read(HISTORY/stage/'protocol.json')
    predecessor = origin
    top = original.get('candidate_count_requested', 8)
    selected = queries
    if stage == RANK:
        predecessor = root/SHORTLIST
        previous = read(predecessor/'data_binding.json')
        if previous['arm'] != arm or previous['queries'] != queries or previous['candidate_count_requested'] != 8:
            raise ValueError(f'The D44 expansion needs the matched D43 shortlist at {predecessor}')
        results = read(predecessor/'results.json') if queries else []
        selected = failed_ranking_seeds(results, len(original['training_seeds']))
    if not set(selected).issubset(plan['eligible_seeds']) or len(queries) > 6:
        raise ValueError(f'Teacher ranking moved outside the original training query budget at {origin}')
    results = []
    if selected:
        entry, _ = instrument(teacher_ranking.main, (
            ('origin = ROOT/"artifacts/orca_benchmark_suite/S09/bc_repair/ppo_improvement_20261018/D38_student_correction_round"',
             'origin = correction_round'),
        ), correction_round=origin)
        options = ['--output', str(output), '--candidate-count', str(top), '--query-seeds', *map(str, selected)]
        with patch.object(sys, 'argv', [sys.argv[0], *options]):
            entry()
        summary = read(output/'summary.json')
        protocol = read(output/'protocol.json')
        results = read(output/'results.json')
        if (summary['cases'] != len(selected) or summary['policy_updates'] or summary['new_search_evaluations']
                or protocol['training_seeds'] != selected or protocol['candidate_count_requested'] != top
                or protocol['origin_sha256'] != digest(origin/'protocol.json')):
            raise ValueError('Long-horizon ranking changed the existing candidate search or cohort')
        subprocess.run([sys.executable, ROOT/'scripts/analyze_s09_teacher_ranking.py', '--folder', output],
                       cwd=ROOT, check=True)
    else:
        output.mkdir(parents=True, exist_ok=True)
        save(output/'summary.json', dict(status='completed', cases=0, short_successes=0, long_successes=0,
                                         canonical_successes=0, policy_updates=0, new_search_evaluations=0))
    source_binding = predecessor/'data_binding.json'
    save(output/'data_binding.json', dict(arm=arm, queries=selected, candidate_count_requested=top,
         candidate_count=sum(row['candidates'] for row in results), source_binding_sha256=digest(source_binding),
         source_protocol_sha256=digest(origin/'protocol.json')))


def report_ranking():
    report, short_results = {}, {}
    for arm in ('original', 'recovery'):
        root = OUTPUT/arm
        shortlist = root/SHORTLIST
        if not (shortlist/'data_binding.json').is_file():
            continue
        short = read(shortlist/'results.json') if (shortlist/'results.json').is_file() else []
        short_results[arm] = {row['seed']: row for row in short}
        full = root/RANK
        detail = {SHORTLIST: read(shortlist/'data_binding.json')}
        if (full/'data_binding.json').is_file():
            detail[RANK] = read(full/'data_binding.json')
            if detail[RANK]['source_binding_sha256'] != digest(shortlist/'data_binding.json'):
                raise ValueError(f'The expanded pool detached from its audited shortlist at {full}')
            expanded = read(full/'results.json') if (full/'results.json').is_file() else []
            cases = []
            for row in expanded:
                before = short_results[arm][row['seed']]
                if (any(row[key] != before[key] for key in ('search_sha256', 'snapshot_sha256', 'short_index', 'short_success'))
                        or row['candidates'] < before['candidates'] or (before['any_candidate_success'] and not row['any_candidate_success'])):
                    raise ValueError(f'Expanded pool changed the physical snapshot or short winner at {full}')
                cases.append(dict(seed=row['seed'], shortlist_count=before['candidates'], expanded_count=row['candidates'],
                                  shortlist_had_success=before['any_candidate_success'], expanded_had_success=row['any_candidate_success'],
                                  shortlist_long_success=before['long_success'], expanded_long_success=row['long_success']))
            detail['pool_expansion_cases'] = cases
        report[arm] = detail
    common = []
    if len(short_results) == 2:
        original, recovery = short_results['original'], short_results['recovery']
        for seed in sorted(original.keys() & recovery.keys()):
            keys = ('short_success', 'long_success', 'any_candidate_success')
            common.append(dict(seed=seed, original={key: original[seed][key] for key in keys},
                               recovery={key: recovery[seed][key] for key in keys}))
    save(OUTPUT/'teacher_ranking_progress.json', dict(arms=report, shared_training_seeds=common))


def collect_ranked(arm, output, plan):
    root = OUTPUT/arm
    base = corrected_base(root)
    teacher = root/RANK
    accepted = read(teacher/'summary.json')['canonical_successes']
    if accepted:
        evidence = read(teacher/'report/evidence.json')
        if evidence['status'] != 'verified' or evidence['summary_sha256'] != digest(teacher/'summary.json'):
            raise ValueError(f'The ranked dataset requires an audited winning candidate at {teacher}')
        entry, _ = instrument(ranked_collection.main, (
            ('assert r["seed"] in meta["seeds"][:split] and r["seed"] not in meta["seeds"][split:]',
             'assert r["seed"] in eligible and r["seed"] not in meta["seeds"][split:]'),
            ('student_correction_episodes=meta["student_correction_episodes"]+len(added)',
             'student_correction_episodes=meta.get("student_correction_episodes", 0)+len(added)'),
        ), eligible=set(plan['eligible_seeds']))
        args = ['--teacher', str(teacher), '--dataset', str(base/'trajectories.npz'), '--output', str(output)]
        with patch.object(sys, 'argv', [sys.argv[0], *args]):
            entry()
    else:
        copied_base(base, output)
        save(output/'summary.json', dict(status='completed', accepted=[], policy_updates=0))
    added = verify_data(base, output, plan, mask_prefix=40)
    if len(added) != accepted:
        raise ValueError('Long-horizon recovery labels differ from the audited winner count')
    save(output/'data_binding.json', dict(arm=arm, added_seeds=added, parent_sha256=digest(base/'trajectories.npz')))


def report_bc():
    results = {}
    matched = {}
    for stage in STUDENTS:
        rows, positions = {}, None
        for arm in ('original', 'recovery'):
            output = OUTPUT/arm/stage
            if not (output/'data_binding.json').is_file():
                continue
            config = read(output/'run_config.json')
            seeds = list(range(config['eval_start'], config['eval_start']+config['eval_count']))
            folder = output/'step_000000000'
            data = read(folder/'episodes.json')
            verify_episodes(data, seeds)
            with np.load(folder/'initial_states.npz', allow_pickle=False) as case:
                np.testing.assert_array_equal(case['seeds'], seeds)
                if positions is not None:
                    np.testing.assert_array_equal(case['qpos'], positions)
                positions = case['qpos']
            rows[arm] = {x['seed']:int(x['success30']) for x in data}
        if rows:
            result = dict(cases=len(next(iter(rows.values()))), successes={a:sum(x.values()) for a,x in rows.items()})
            if len(rows) == 2:
                result['recovery_minus_original'] = paired(rows['recovery'], rows['original'])
            results[stage] = result
            if stage in (LONG_DATA, WINDOW, EXPERTS, ADAPTER):
                matched[stage] = (rows, positions)
    for stage, control, name in ((WINDOW, LONG_DATA, 'minus_ordinary_ranked_bc'),
                                 (ADAPTER, EXPERTS, 'minus_full_feedback_bc')):
        if stage in matched and control in matched:
            rows, positions = matched[stage]
            control_rows, control_pos = matched[control]
            np.testing.assert_array_equal(positions, control_pos)
            results[stage][name] = {arm: paired(scores, control_rows[arm]) for arm, scores in rows.items()}
    save(OUTPUT/'feedback_bc_progress.json', results)


def report_ppo():
    results = {}
    steps = (0, 40960)
    for arm in ('original', 'recovery'):
        full = SPECIALISTS/arm/FEEDBACK_PPO
        residual = RESIDUALS/arm/FEEDBACK_RESIDUAL
        if not all((folder/'verified_development.json').is_file() for folder in (full, residual)):
            continue
        weight = digest(OUTPUT/arm/EXPERTS/'step_000000000/params.pkl')
        if (read(full/'run_config.json')['checkpoint_sha256'] != weight
                or read(residual/'learned_base_config.json')['base_sha256'] != weight):
            raise ValueError('The two feedback PPO variants use different supervised start policies')
        left, qpos, left_curve = development(full, read(HISTORY/FEEDBACK_PPO/'run_config.json'), steps)
        right, there, right_curve = development(residual, read(HISTORY/FEEDBACK_RESIDUAL/'run_config.json'), steps)
        np.testing.assert_allclose(qpos, there, atol=2e-7, rtol=0)
        results[arm] = dict(source_bc_sha256=weight, steps=steps, full_target=left_curve, residual=right_curve,
                            residual_minus_full_target={step:paired(right[step], left[step]) for step in steps})
    save(OUTPUT/'feedback_ppo_progress.json', results)


def pipeline(arm):
    root = OUTPUT/arm
    for step in STAGES:
        if step == NEW_DATA and not (root/CORRECT/'trajectories.npz').is_file():
            save(root/'corrected_bc_availability.json', dict(available=False, correction_accepted=0))
            continue
        if step == WINDOW and not read(root/RANKED/'data_binding.json')['added_seeds']:
            save(root/'recovery_window_availability.json', dict(available=False, new_ranked_recoveries=0))
            continue
        run_stage(root/step, Path(__file__).resolve(), '--arm', arm, '--stage', step, receipt='data_binding.json')
        if not (root/step/'data_binding.json').is_file():
            raise ValueError(f'Feedback stage {step} has no committed data provenance')
        report_bc()
        if step in (SHORTLIST, RANK):
            report_ranking()
        if step == DISTURBANCE:
            report_disturbance()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('original', 'recovery'))
    parser.add_argument('--stage', choices=STAGES)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--report-ppo', action='store_true')
    parser.add_argument('--audit-disturbance', action='store_true')
    parser.add_argument('--audit-recovery-window', action='store_true')
    parser.add_argument('--audit-teacher-ranking', action='store_true')
    parser.add_argument('--audit-feedback-adapter', action='store_true')
    args = parser.parse_args()
    if args.audit_disturbance:
        result = historical_disturbance()
        save(OUTPUT/'archived_d39_check.json', result)
        print(result)
        return
    if args.audit_recovery_window:
        result = historical_window()
        save(OUTPUT/'archived_recovery_window.json', result)
        print(result)
        return
    if args.audit_teacher_ranking:
        result = ranking_archive()
        save(OUTPUT/'archived_teacher_ranking_check.json', result)
        print(result)
        return
    if args.audit_feedback_adapter:
        result = historical_adapter()
        save(OUTPUT/'archived_feedback_adapter_check.json', result)
        print(result)
        return
    if args.report_ppo:
        report_ppo()
        return
    if args.arm is None:
        parser.error('Supply the feedback mapping arm')
    if not args.stage:
        pipeline(args.arm)
        return
    if args.output is None:
        parser.error('Supply the stage output directory')
    plan = read(OUTPUT/'archive_plan.json')
    if args.stage == EARLY:
        collect_early(args.arm, args.output, plan)
    elif args.stage == CORRECT:
        collect_corrections(args.arm, args.output, plan)
    elif args.stage == DISTURBANCE:
        run_disturbance(args.arm, args.output, plan)
    elif args.stage in (SHORTLIST, RANK):
        rank_corrections(args.arm, args.output, args.stage, plan)
    elif args.stage == RANKED:
        collect_ranked(args.arm, args.output, plan)
    elif args.stage == TAKEOVER:
        run_takeover(args.arm, args.output)
    elif args.stage == GAIN:
        run_feedback_gain(args.arm, args.output)
    else:
        train_bc(args.arm, args.output, args.stage)


if __name__ == '__main__':
    main()
