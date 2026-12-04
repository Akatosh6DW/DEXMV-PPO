"""Train and compare the recovery-mapped reference on the original CAP task."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np

from fit_s19_fixed_cap import SUITE
from report_s19_cube import convergence
from run_s19_early_cube import wait_for_memory
from s19_fixed_cap_scout import FORMAL, ROOT, TESTING, TRAINING, audit, digest, read


FIT = SUITE/'map_R1/fit.json'
CPU_GATE = FORMAL/'CAP23_native_cpu_gate/report.json'
STEPS = tuple(range(0, 655_361, 81_920))


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def fitted(protocol):
    fit = read(FIT)
    source, model = Path(protocol['reference']), Path(protocol['model'])/'model.xml'
    path = FIT.with_name('recovery_reference.npz')
    if (fit['source_sha256'] != digest(source) or fit['model_sha256'] != digest(model)
            or fit['methods']['recovery']['reference_sha256'] != digest(path)):
        raise ValueError('The selected CAP R1 mapping does not match the original experiment')
    return path, dict(fit_sha256=digest(FIT), reference_sha256=digest(path),
                      candidate=fit['methods']['recovery']['candidate'], phase_label_only=True)


def factory(kind, mapped):
    def make(*args, **kwargs):
        env = kind(*args, **kwargs)
        if mapped:
            import jax.numpy as jp

            with np.load(mapped, allow_pickle=False) as a:
                ctrl = a['ctrl']
            if (ctrl.shape != env.reference_ctrl.shape or not np.isfinite(ctrl).all()
                    or (ctrl < np.asarray(env.low)-1e-7).any() or (ctrl > np.asarray(env.high)+1e-7).any()
                    or (np.abs(np.diff(np.vstack((env.initial, ctrl)), axis=0)) > .100001).any()):
                raise ValueError('CAP mapping violates the original actuator contract')
            env.reference_ctrl = jp.asarray(ctrl)
        return env
    return make


def train(protocol, seed, arm, steps, mapped, binding):
    import jax
    import train_oakink_cap as legacy
    from audit_oakink_cap_run import audit_trace
    from s19_ppo_resume import EpochStore, implementation, instrument

    output = SUITE/'training'/f'{arm}_s{seed}'
    settings = protocol['configuration'].copy()
    if steps != STEPS[-1]:
        settings.update(evals=2, eval_count=2)
    args = ['--method', 'residual', '--model', protocol['model'], '--reference', protocol['reference'],
            '--gate', str(CPU_GATE), '--seed', str(seed), '--steps', str(steps), '--output', str(output)]
    for name, value in settings.items():
        args.extend(('--'+name.replace('_', '-'), str(value)))
    ppo, library = implementation()
    if jax.default_backend() != 'cpu':
        raise RuntimeError('The CAP reproduction uses the CPU scoring runtime')
    resume = (output/'ppo_state.pkl').is_file()
    recipe = dict(args=args, original_protocol_sha256=digest(TRAINING/'protocol.json'),
                  mapping=binding, wrapper_sha256=digest(__file__), library_sha256=library)
    store = EpochStore(output/'ppo_state.pkl', recipe)
    if not (output/'complete.json').is_file():
        if output.exists() and not resume:
            output.rename(output.with_name(f'{output.name}.partial.{time.time_ns()}'))
        saved = store.load() if resume else None
        existing = []
        if saved:
            with (output/'metrics.csv').open() as stream:
                existing = [{k: int(v) if k == 'step' else float(v) for k, v in row.items()}
                            for row in csv.DictReader(stream)]
            if not existing or existing[-1]['step'] > saved[1]:
                raise ValueError('CAP steps and resumable PPO state disagree')

        def optimizer(**kwargs):
            return ppo(**kwargs, s19_restore=saved, s19_commit=store.save)

        entry, _ = instrument(legacy.main, (
            ('jax.default_backend() == "gpu"', 'jax.default_backend() == "cpu"'),
            ('args.output.mkdir(parents=True, exist_ok=False)', 'args.output.mkdir(parents=True, exist_ok=resume)'),
            ('    rows, started = [], time.monotonic()', '    rows, started = list(old_rows), time.monotonic()'),
            ('    def callback(step, make_policy, current):\n', '    def callback(step, make_policy, current):\n'
             '        if rows and int(step) <= rows[-1]["step"]:\n            return\n'),
            ('    config["binary_model_sha256"] =', '    config["s19"] = recipe\n    config["binary_model_sha256"] ='),
            ('        with (args.output / "metrics.csv").open("w") as f:\n',
             '        temporary = args.output / "metrics.tmp"\n        with temporary.open("w") as f:\n'),
            ('        np.savez_compressed(checkpoint / "trajectories.npz", **trace)\n',
             '        physical = audit_trace(env, trace)\n'
             '        (checkpoint/"episodes.json").write_text(json.dumps(physical["episodes"])+"\\n")\n'
             '        np.savez_compressed(checkpoint/"trajectories.npz", **{k: v[:2] for k, v in trace.items()})\n'
             '        temporary.replace(args.output/"metrics.csv")\n'),
        ), OakInkCap=factory(legacy.OakInkCap, mapped), resume=resume, old_rows=existing,
            recipe=recipe, audit_trace=audit_trace)
        with patch.object(legacy.train, 'train', optimizer), patch.object(sys, 'argv', [sys.argv[0], *args]):
            entry()
    proof = read(output/'complete.json')
    if (proof['last']['step'] != steps or read(output/'run_config.json')['s19'] != recipe
            or proof['final_params_sha256'] != digest(output/f'step_{steps:09d}/params.pkl')):
        raise ValueError(f'CAP checkpoint does not match its fixed training recipe: {output}')
    return output


def evaluation(run, destination, scenario, step, protocol, mapped=None, baseline=None, seeds=None,
               *, minimum_memory=None):
    frozen = protocol['evaluation_seeds'] if seeds is None else seeds
    weight = None if baseline else digest(run/f'step_{step:09d}/params.pkl')
    config = read(run/'run_config.json')
    binding = config.get('s19')
    if binding is None and (run/'s19.json').is_file():
        binding = read(run/'s19.json')
    mapping = (binding or {}).get('mapping') or {}
    if (config['model_sha256'] != digest(Path(protocol['model'])/'model.xml')
            or config['reference_sha256'] != digest(protocol['reference'])
            or (mapped and mapping.get('reference_sha256') != digest(mapped))):
        raise ValueError(f'CAP test input differs from its training scene or mapping: {run}')
    lock = dict(source_training_sha256=digest(run/'run_config.json'), scenario=scenario, seeds=frozen,
                step=step, checkpoint_sha256=weight, baseline=baseline,
                mapping_sha256=digest(mapped) if mapped else None)
    done = destination/'report.json'
    if not done.exists():
        wait_for_memory(minimum_memory, 'CAP')
        import evaluate_oakink_cap as legacy
        from s19_ppo_resume import instrument

        if destination.exists():
            destination.rename(destination.with_name(f'{destination.name}.partial.{time.time_ns()}'))
        function, _ = instrument(legacy.evaluate, (
            ('    if not development:\n'
             '        protocol = check_protocol(cfg["protocol"])\n'
             '        assert not cfg["development"] and json.loads((run / "formal_audit.json").read_text())["passed"]\n'
             '        seeds = protocol["evaluation_seeds"]\n'
             '    else:\n        seeds = [19020, 19021]\n', '    seeds = heldout\n'),
            ('f"step_{cfg[\'steps\']:09d}/params.pkl"', 'f"step_{selected_step:09d}/params.pkl"'),
            ('    np.savez_compressed(output / "trajectories.npz", **trace)\n',
             '    np.savez_compressed(output/"initial_states.npz", qpos=trace["reset_qpos"][:, 0], seeds=seeds)\n'
             '    np.savez_compressed(output/"trajectories.npz", **{key: value[:2] for key, value in trace.items()})\n'),
            ('    (output / "report.json").write_text', '    report["s19"] = binding\n'
             '    (output / "report.json").write_text'),
        ), OakInkCap=factory(legacy.OakInkCap, mapped), selected_step=step, heldout=frozen, binding=lock)
        function(run, scenario, destination, baseline, development=seeds is not None)
    report = read(done)
    if report['s19'] != lock or report['overrides'] != protocol['scenarios'][scenario]:
        raise ValueError(f'CAP evaluation uses different inputs: {destination}')
    bins = report['independent_audit']['episodes']
    if len(bins['success']) != len(frozen) or not np.isclose(np.mean(bins['success']), report['metrics']['success']):
        raise ValueError(f'Missing CAP successes: {destination}')
    with np.load(destination/'initial_states.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['seeds'], frozen)
        if seeds is None:
            original = next(path for path in TESTING.glob(f'evaluations_*/s401_residual__{scenario}/trajectories.npz'))
            with np.load(original, allow_pickle=False) as historical:
                np.testing.assert_allclose(z['qpos'], historical['reset_qpos'][:, 0], atol=1e-7, rtol=0)
    return report['metrics']


def command(*options):
    subprocess.run([sys.executable, str(Path(__file__)), *map(str, options)], cwd=ROOT, check=True)


def paired_convergence(curves, seeds):
    data = {}
    for arm in ('original_cpu', 'archived_residual', 'archived_guided', 'archived_pure'):
        pairs = {}
        for seed in seeds:
            left, right = (curves.get(f'{key}/{seed}') for key in ('recovery_R1', arm))
            if left is None or right is None:
                continue
            a, b = (curve['convergence']['first_confirmed_step'] for curve in (left, right))
            pairs[seed] = dict(mapped_threshold_step=a, control_threshold_step=b,
                               delta_steps=a-b if a is not None and b is not None else None,
                               delta_auc=left['convergence']['auc']-right['convergence']['auc'],
                               delta_final_success=left['full_success'][-1]-right['full_success'][-1])
        data[arm] = pairs
    return data


def run(protocol, endpoints, minimum_memory=None):
    mapped, binding = fitted(protocol)
    results, curves = {}, {}
    for seed in protocol['seeds']:
        for arm in ('recovery_R1', 'original_cpu', 'archived_residual', 'archived_guided', 'archived_pure'):
            current = SUITE/'training'/f'{arm}_s{seed}'
            learned = arm == 'recovery_R1'
            archived = arm.startswith('archived_')
            if archived:
                path = TRAINING/f"s{seed}_{arm.removeprefix('archived_')}"
            else:
                if not (current/'complete.json').is_file():
                    print('CAP TRAIN', seed, arm, flush=True)
                    wait_for_memory(minimum_memory, 'CAP')
                command('--stage', 'train-arm', '--arm', arm, '--seed', seed)
                path = current
            collected = {}
            for scene in protocol['scenarios']:
                points = STEPS if scene == 'nominal' else (STEPS[-1],)
                for step in points:
                    if archived and step == STEPS[-1]:
                        metrics = endpoints[path.name, scene, None]
                    else:
                        target = SUITE/'heldout'/f'{arm}_s{seed}'/scene/f'step_{step:09d}'
                        metrics = evaluation(path, target, scene, step, protocol, mapped if learned else None,
                                             minimum_memory=minimum_memory)
                    collected[scene, step] = metrics
                    results[f'{arm}/{seed}/{scene}/{step}'] = metrics
            scores = np.asarray([collected['nominal', step]['success'] for step in STEPS])
            curves[f'{arm}/{seed}'] = dict(full_success=scores.tolist(),
                release=[collected['nominal', step]['release_rate'] for step in STEPS],
                convergence=convergence(np.asarray(STEPS), scores, .75))
            write(SUITE/'comparison.json', dict(complete=False, mapping=binding, curves=curves, checkpoints=results,
                  paired_convergence=paired_convergence(curves, protocol['seeds'])))
    parent = SUITE/'training/recovery_R1_s401'
    for scene in protocol['scenarios']:
        target = SUITE/'heldout/reference_R1'/scene
        results[f'reference_R1/{scene}'] = evaluation(parent, target, scene, 0, protocol, mapped, 'video',
                                                      minimum_memory=minimum_memory)
    write(SUITE/'comparison.json', dict(complete=True, mapping=binding, steps=list(STEPS), checkpoints=results,
          curves=curves, paired_convergence=paired_convergence(curves, protocol['seeds']),
          archived_endpoints={'/'.join(map(str, key)): value for key, value in endpoints.items()}))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('full', 'train-arm', 'smoke'), required=True)
    p.add_argument('--seed', type=int, default=401)
    p.add_argument('--arm', choices=('recovery_R1', 'original_cpu'), default='recovery_R1')
    p.add_argument('--minimum-memory-kib', type=int)
    args = p.parse_args()
    if args.minimum_memory_kib is not None and args.minimum_memory_kib <= 0:
        p.error('Available memory threshold must be positive')
    sys.path.insert(0, str(ROOT/'Aero-Hand/sim_rl/mujoco_playground'))
    protocol, endpoints = audit()
    if args.stage == 'full':
        return run(protocol, endpoints, args.minimum_memory_kib)
    if args.seed not in protocol['seeds']:
        p.error('Use a registered CAP training seed')
    if args.stage == 'smoke':
        mapped = SUITE.parent/'CAP_F01_map_scout/candidate_5.npz'
        binding = dict(probe=True, reference_sha256=digest(mapped))
        path = train(protocol, args.seed, 'smoke_R1', 8192, mapped, binding)
        evaluation(path, SUITE/'smoke_scoring', 'mass05', 8192, protocol, mapped, seeds=[28620, 28621])
    else:
        mapped, binding = fitted(protocol) if args.arm == 'recovery_R1' else (None, None)
        train(protocol, args.seed, args.arm, STEPS[-1], mapped, binding)


if __name__ == '__main__':
    main()
