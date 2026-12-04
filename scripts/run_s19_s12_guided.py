"""Compare original and R1 S12 demonstrations through the matched guided PPO."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys
from time import sleep
from unittest.mock import patch

import numpy as np

from report_orca_suite import bootstrap_interval
from report_s19_cube import paired
from run_s19_s12 import (ARCHIVE, END, OUTPUT, ROOT, STEPS, digest, frozen, keep_partial, mapping,
                         nominal_learning_curves, nominal_prefix_comparisons, paired_checkpoint_gain,
                         panel, read, train, validate_nominal_replay_workers, write)
from run_s19_s12_development import TEACHER, check_dataset, destination, wait_memory


OUT = OUTPUT/'guided_demonstrations'
ARMS = {'guided_replay': 'original', 'recovery_guided': 'recovery'}
SEED = 25212
DEVELOPMENT = list(range(251010, 251018))
DIAGNOSTICS = {
    'mask_feedback': 'V2_A01_guided_s25212_phase_mask',
    'restore_bc_backbone': 'V2_A02_guided_s25212_bc_backbone',
}
DT = (.0002, .0001, .00005)


def scores(path):
    episodes = read(path/'episodes.json')
    summary = read(path/'summary.json')
    if ([row['seed'] for row in episodes] != DEVELOPMENT or summary['status'] != 'completed'
            or summary['count'] != len(episodes)):
        raise ValueError(f'S12 diagnostic did not cover the archived development states at {path}')
    data = {}
    for row in episodes:
        trace = path/f"trajectory_{row['seed']}.npz"
        with np.load(trace, allow_pickle=False) as store:
            if bool(store['success15'][-1]) != row['success15']:
                raise ValueError(f'Invalid S12 diagnostic scoring for {trace}')
            if not np.isclose(store['min_volume_ratio'].min(), row['min_volume_ratio'], atol=1e-8, rtol=0):
                raise ValueError(f'Invalid S12 diagnostic volume at {trace}')
        data[row['seed']] = dict(success=int(row['success15']), trace_sha256=digest(trace), hold=row['best_hold_sec'])
    np.testing.assert_allclose(np.mean([e['success'] for e in data.values()]), summary['success15'], atol=1e-12)
    return data


def timestep_audit(output, source):
    result = read(output/'report.json')
    if (Path(result['source_trace']).resolve() != source.resolve() or result['source_sha256'] != digest(source)
            or tuple(row['config']['timestep'] for row in result['runs']) != DT):
        raise ValueError(f'S12 timestep diagnostic changed its fixed input at {output}')
    for row in result['runs']:
        directory = output/f"dt_{row['config']['timestep']:.8f}"
        if row != read(directory/'report.json'):
            raise ValueError(f'S12 timestep summary differs at {directory}')
        with np.load(directory/'trajectory.npz', allow_pickle=False) as trace:
            count = len(trace['qpos']) if 'qpos' in trace else 0
            if count != row['completed_control_steps']:
                raise ValueError(f'S12 timestep trace is incomplete at {directory}')
            if count and not np.isclose(trace['min_volume_ratio'].min(), row['min_volume_ratio'], atol=1e-8, rtol=0):
                raise ValueError(f'Invalid S12 timestep volume at {directory}')
    original = result['runs'][0]['qpos_max_difference_from_source']
    if original is None or original > 2e-7:
        raise ValueError(f'Original S12 timestep did not reproduce its source at {output}')
    return result


def audit():
    source = ARCHIVE/'training'/f'guided_s{SEED}'
    runs = {}
    for name, job in DIAGNOSTICS.items():
        path = ARCHIVE.parent/job
        config = read(path/'config.json')
        checkpoint, bc = source/'params.pkl', source/'bc_params.pkl'
        if (Path(config['source_run']) != source or config['checkpoint_sha256'] != digest(checkpoint)
                or config.get('variant', 'mask_feedback') != name
                or config.get('bc_checkpoint_sha256', digest(bc)) != digest(bc)):
            raise ValueError(f'Archived S12 guidance diagnostic is detached at {path}')
        runs[name] = scores(path)
    step_run = ARCHIVE.parent/'V2_N01_guided_inversion_replay'
    replay = timestep_audit(step_run, source/'step_000010240/trajectory_251010.npz')
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT/'archived_diagnostics.json', dict(seed=SEED, development_seeds=DEVELOPMENT, guidance=runs,
                                               timestep=replay))
    print('Verified both historical BC feedback interventions and three timestep replays', flush=True)


def run_probe(args):
    import probe_s12_feedback as probe
    from s19_ppo_resume import instrument
    from s19_s12_entry import reference_factory

    reference = args.reference or probe.REFERENCE
    entry, _ = instrument(probe.main, (), REFERENCE=reference,
                         OrcaS12Grasp=reference_factory(args.reference, None))
    argv = [sys.argv[0], '--run', str(args.run), '--output', str(args.output), '--variant', args.probe,
            '--eval-start', str(DEVELOPMENT[0]), '--eval-count', str(len(DEVELOPMENT)), '--physics-workers', str(args.workers)]
    with patch.object(sys, 'argv', argv):
        entry()


def command(script, *argv):
    subprocess.run([sys.executable, '-u', str(script), *map(str, argv)], cwd=ROOT, check=True)


def diagnose(arm, source, reference, workers, minimum):
    base = OUT/'diagnostics'/arm
    base.mkdir(parents=True, exist_ok=True)
    raw = {step: {e['seed']: int(e['success15']) for e in read(source/f'step_{step:09d}/episodes.json')}
           for step in (0, END)}
    expected = dict(source_sha256=digest(source/'run_config.json'), bc_sha256=digest(source/'bc_params.pkl'),
                    endpoint_sha256=digest(source/'params.pkl'), reference_sha256=digest(reference) if reference else None)
    identity = base/'protocol.json'
    if identity.is_file() and read(identity) != expected:
        raise ValueError(f'S12 intervention inputs changed at {base}')
    write(identity, expected)
    variants = {}
    for name in DIAGNOSTICS:
        output = base/name
        if not (output/'summary.json').is_file():
            wait_memory(minimum)
            if output.exists():
                keep_partial(output)
            options = ('--reference', reference) if reference else ()
            command(Path(__file__), '--probe', name, '--run', source, '--output', output, '--workers', workers, *options)
        config = read(output/'config.json')
        if (Path(config['source_run']).resolve() != source.resolve() or config['variant'] != name
                or config['checkpoint_sha256'] != expected['endpoint_sha256']
                or config['bc_checkpoint_sha256'] != expected['bc_sha256']):
            raise ValueError(f'New S12 intervention ancestry changed at {output}')
        checked = scores(output)
        variants[name] = dict(count=sum(e['success'] for e in checked.values()),
                              against_endpoint=paired({s:v['success'] for s,v in checked.items()}, raw[END]))
    timestep = base/'timestep'
    recorded = source/'step_000010240/trajectory_251010.npz'
    if not (timestep/'report.json').is_file():
        if timestep.exists():
            keep_partial(timestep)
        command(ROOT/'scripts/replay_s12_timestep.py', '--run', source, '--trace', recorded,
                '--output', timestep, '--timesteps', *DT)
    result = timestep_audit(timestep, recorded)
    write(base/'comparison.json', dict(initial=sum(raw[0].values()), endpoint=sum(raw[END].values()),
                                      interventions=variants, timestep=result['runs']))


def teacher_data():
    data, costs = {}, {}
    for arm, mapping_arm in ARMS.items():
        path = destination(TEACHER, mapping_arm)
        print('Waiting for the verified CPU S12 demonstration collection', mapping_arm, flush=True)
        while not (path/'s19.json').is_file():
            sleep(30)
        config = read(path/'run_config.json')
        dataset, seeds = check_dataset(path, config)
        if dataset is None:
            write(OUT/'verified_progress.json', dict(status='insufficient_demonstrations', arm=arm,
                                                     qualified_seeds=seeds, required=4))
            return None, {}
        if config['backend'] != 'cpu':
            raise ValueError(f'Regenerated S12 demonstration was collected on a different backend: {path}')
        data[arm] = dataset
        costs[arm] = collection_cost(path, config['soft_config']['control_dt'], seeds)
    return data, costs


def collection_cost(path, control_dt, selected_seeds):
    folder = path/'step_000000000'
    episodes = read(folder/'episodes.json')
    steps = {}
    for episode in episodes:
        seed = episode['seed']
        with np.load(folder/f'trajectory_{seed}.npz', allow_pickle=False) as trace:
            count = len(trace['time'])
        if not np.isclose(count*control_dt, episode['duration_sec'], rtol=0., atol=1e-9):
            raise ValueError(f'S12 demonstration duration differs from its saved trace at {path}, seed {seed}')
        steps[seed] = count
    return dict(attempted_episodes=len(episodes), selected_episodes=len(selected_seeds),
                simulated_control_steps=sum(steps.values()),
                selected_control_steps=sum(steps[seed] for seed in selected_seeds))


def report(study, outcomes, datasets, offline_costs):
    curves, learning = nominal_learning_curves(study, outcomes, 'recovery_guided', ('guided_replay',))
    prefixes = nominal_prefix_comparisons(study, outcomes, 'recovery_guided', ('guided_replay',))
    comparisons = {}
    for condition in study['conditions']:
        steps = STEPS if condition == 'nominal' else (0, END)
        for step in steps:
            complete = [s for s in study['train_seeds'] if
                        all((condition, step, f'{arm}_s{s}') in outcomes for arm in ARMS)]
            if complete:
                deltas = np.stack([outcomes[condition, step, f'recovery_guided_s{s}']['strict']-
                                   outcomes[condition, step, f'guided_replay_s{s}']['strict'] for s in complete])
                summary = dict(training_seeds=complete, rate_difference=float(deltas.mean()),
                               crossed_bootstrap_95=bootstrap_interval(deltas) if len(complete) > 1 else None)
                gain = paired_checkpoint_gain(outcomes, condition, step, 'recovery_guided', 'guided_replay', complete)
                if gain is not None:
                    summary['gain_from_step_zero'] = gain
                comparisons[f'{condition}/{step}'] = summary
    panels = {f'{c}/{step}/{arm}': dict(value, strict=int(value['strict'].sum()), count=len(value['strict']))
              for (c, step, arm), value in outcomes.items()}
    expected = len(study['train_seeds'])*2*(len(STEPS)+2*(len(study['conditions'])-1))
    diagnostics = {arm:read(OUT/'diagnostics'/arm/'comparison.json') for arm in ARMS
                   if (OUT/'diagnostics'/arm/'comparison.json').is_file()}
    write(OUT/'verified_progress.json', dict(complete=len(outcomes)==expected and len(diagnostics)==2,
          expected_panels=expected, verified_panels=len(outcomes),
          dataset_sha256={arm: digest(path) for arm, path in datasets.items()},
          offline_costs=offline_costs,
          online_steps=STEPS, convergence=curves, nominal_learning_comparisons=learning,
          nominal_prefix_comparisons=prefixes,
          strict_paired_differences=comparisons, panels=panels,
          development_diagnostics=diagnostics))


def workflow(workers, minimum):
    audit()
    datasets, collection_costs = teacher_data()
    if datasets is None:
        return
    study, _, anchors = frozen()
    reference, label_cost = mapping()
    nominal_workers = validate_nominal_replay_workers(study, anchors, reference, workers, minimum)
    offline_costs = dict(demonstration_collection=collection_costs, recovery_mapping=label_cost)
    references = {'guided_replay': None, 'recovery_guided': reference}
    source_reference = read(ARCHIVE/'training'/f'guided_s{SEED}'/'run_config.json')['reference_sha256']
    for arm, ref in references.items():
        expected = digest(ref) if ref else source_reference
        if read(datasets[arm].parent/'run_config.json')['reference_sha256'] != expected:
            raise ValueError(f'S12 demonstration provenance differs for {arm}')
    outcomes = {}
    diagnostic_runs = {}
    for seed in study['train_seeds']:
        runs = {}
        for arm in references:
            label = f'{arm}_s{seed}'
            print('S12', label, 'matched BC and PPO', flush=True)
            runs[arm] = train(study, arm, seed, workers, reference, datasets[arm], minimum_memory=minimum)
        if seed == SEED:
            diagnostic_runs = runs
        for condition, options in study['conditions'].items():
            steps = STEPS if condition == 'nominal' else (0, END)
            for step in steps:
                for arm, ref in references.items():
                    label = f'{arm}_s{seed}'
                    outcomes[condition, step, label] = panel(runs[arm], label, step, condition, options['seeds'],
                                                             anchors[condition],
                                                             nominal_workers if condition == 'nominal' else workers,
                                                             ref, minimum_memory=minimum,
                                                             preserve_worker_count=condition == 'nominal')
                    print(label, condition, step, int(outcomes[condition, step, label]['strict'].sum()), flush=True)
                report(study, outcomes, datasets, offline_costs)
    for arm, run in diagnostic_runs.items():
        diagnose(arm, run, references[arm], workers, minimum)
        report(study, outcomes, datasets, offline_costs)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--workers', type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument('--minimum-memory-kib', type=int, default=3_670_016)
    parser.add_argument('--probe', choices=DIAGNOSTICS)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--reference', type=Path)
    args = parser.parse_args()
    if args.minimum_memory_kib <= 0:
        parser.error('Available memory threshold must be positive')
    os.environ['JAX_PLATFORMS'] = 'cpu'
    playground = str(ROOT/'Aero-Hand/sim_rl/mujoco_playground')
    os.environ['PYTHONPATH'] = playground+os.pathsep+os.environ.get('PYTHONPATH', '')
    sys.path.insert(0, playground)
    if args.audit:
        audit()
    elif args.probe is not None:
        if args.run is None or args.output is None:
            parser.error('An S12 intervention requires its source run and output directory')
        run_probe(args)
    else:
        workflow(args.workers, args.minimum_memory_kib)


if __name__ == '__main__':
    main()
