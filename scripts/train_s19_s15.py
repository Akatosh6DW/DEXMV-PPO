"""Replay S15's base and correction PPO recipes on CPU with an optional S19 map."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch

import jax

import run_s15_job as historical
from s13_runtime import digest, write_csv
from s19_ppo_resume import EpochStore, implementation, instrument


ROOT = historical.runner.ROOT
DESTINATION = ROOT/'artifacts/orca_benchmark_suite/S19/S15'
CONTACT_INPUT = ROOT/'artifacts/orca_benchmark_suite/S14/contact_v2_inputs'


def read_rows(path, maximum_step):
    if not path.exists():
        return []
    with path.open() as stream:
        rows = []
        for row in csv.DictReader(stream):
            condition = row.pop('condition', None)
            parsed = {key: int(value) if key == 'step' else float(value) for key, value in row.items()}
            if condition is not None:
                parsed['condition'] = condition
            rows.append(parsed)
    steps = [row['step'] for row in rows]
    if sorted(set(steps)) != steps or (steps and steps[-1] > maximum_step):
        raise ValueError(f'Inconsistent metrics and training state: {path}')
    return rows


def stage_input(reference, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for name, source in (('model.xml', CONTACT_INPUT/'model.xml'), ('reference.npz', reference)):
        path = destination/name
        if not path.is_symlink():
            path.symlink_to(source.resolve())
        if path.resolve() != source.resolve():
            raise ValueError(f'Staged input has a different source: {path}')


def random_push_training_env(friction, task, model, arm, reference, *, condition, **kwargs):
    import mujoco
    from run_s16_random_push import RandomPushCylinder

    if task != 'S07' or condition != 'push960':
        raise ValueError('S16 random pushes require the registered S07 training condition')
    env = RandomPushCylinder(model, arm, reference, **kwargs)
    if friction != 1.:
        compiled = env.mj_model
        compiled.geom_friction[compiled.geom_contype != 0, 0] *= friction
        mujoco.mj_setConst(compiled, mujoco.MjData(compiled))
    return env


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path)
    parser.add_argument('--map-mode', choices=('original', 'fixed', 'nominal', 'recovery'), default='recovery')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--method', choices=historical.METHODS, required=True)
    parser.add_argument('--stage', choices=('base', 'adapt'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--base-checkpoint', type=Path)
    parser.add_argument('--random-push-friction', type=float,
                        help='Use the S16 randomized push onset during adaptation')
    args, runner_args = parser.parse_known_args()
    output = args.output.resolve()
    if not output.is_relative_to(DESTINATION) or '--input' in runner_args or '--checkpoint' in runner_args:
        parser.error('Use a run directory under S19/S15 and the archived S15 contact scene')
    if (args.stage == 'adapt') != bool(args.base_checkpoint):
        parser.error('Only adaptation uses a frozen --base-checkpoint')
    if args.random_push_friction is not None and (
            args.stage != 'adapt' or not .6 <= args.random_push_friction <= 1.):
        parser.error('S16 random push training requires adaptation and friction in [0.6, 1]')
    model, reference = CONTACT_INPUT/'model.xml', CONTACT_INPUT/'reference.npz'
    input_dir = CONTACT_INPUT
    if args.fit:
        if args.method != 'residual':
            parser.error('The S19 mapping is a residual-policy reference')
        fit = json.loads(args.fit.read_text())
        if (fit['task'] != 'S07' or fit['model_sha256'] != digest(model)
                or fit['source_sha256'] != digest(reference)):
            raise ValueError('The fit must use the archived S15 contact scene and reference')
        reference = args.fit.with_name(f'{args.map_mode}_reference.npz')
        if digest(reference) != fit['methods'][args.map_mode]['ref_sha256']:
            raise ValueError('Mapped reference is inconsistent with the fit')
        input_dir = output.with_name(f'{output.name}_input')
        stage_input(reference, input_dir)

    archived = ['--stage', args.stage, '--method', args.method, '--input', str(input_dir),
                '--output', str(output), *runner_args]
    if args.stage == 'adapt':
        archived += ['--base-checkpoint', str(args.base_checkpoint), '--train-condition', 'push960']
    curriculum = '--reset-stage' in runner_args
    if curriculum and (args.stage != 'base' or args.method not in ('ppo', 'residual')):
        parser.error('S16 curriculum uses a pure PPO or video-residual base recipe')
    runner = historical.runner
    ppo, library = implementation()
    recipe = dict(command=archived, model_sha256=digest(model), reference_sha256=digest(reference),
                  model_assets_sha256=historical.model_assets(model),
                  parent_sha256=digest(args.base_checkpoint) if args.base_checkpoint else None,
                  library_sha256=library, sources_sha256={Path(module.__file__).name: digest(module.__file__)
                                                        for module in (historical, runner)})
    make_training_env = historical.make_env
    random_push = None
    if args.random_push_friction is not None:
        from functools import partial
        import run_s16_random_push as timing

        source = Path(timing.__file__)
        random_push = dict(pulses_per_episode=1, onset_steps=[timing.FIRST_STEP, timing.LAST_STEP],
                           onset_distribution='discrete uniform, independent of direction',
                           duration_control_steps=timing.PULSE_STEPS, force_n=timing.FORCE_N,
                           training_friction_scale=args.random_push_friction, policy_observes_onset=False,
                           evaluation_push_unchanged=True, source_sha256=digest(source))
        recipe['sources_sha256'][source.name] = digest(source)
        recipe['random_push'] = random_push
        make_training_env = partial(random_push_training_env, args.random_push_friction)
    transition = None
    if args.stage == 'base' and args.method == 'guided':
        import run_s15_bc_transition as transition

        recipe['sources_sha256'][Path(transition.__file__).name] = digest(transition.__file__)
    curriculum_entry = None
    if curriculum:
        import run_s16_curriculum as curriculum_study

        recipe['sources_sha256'][Path(curriculum_study.__file__).name] = digest(curriculum_study.__file__)
        for flag in ('--curriculum-parent', '--geometry-probe'):
            if flag in runner_args:
                source = Path(runner_args[runner_args.index(flag)+1])
                paths = (source/'config.json', source/'summary.json') if flag == '--geometry-probe' else (source,)
                recipe[flag] = {str(path): digest(path) for path in paths}
    store = EpochStore(output/'ppo_state.pkl', recipe)
    saved_recipe = output/'s19_resume.json'
    if args.resume and json.loads(saved_recipe.read_text()) != recipe:
        raise ValueError('The resumed job must use the same S15 recipe and inputs')
    saved = store.load() if args.resume and store.path.exists() else None
    max_step = int(saved[1]) if saved else 0

    def records(name):
        return read_rows(output/name, max_step) if args.resume else []

    def train_on_cpu(**kwargs):
        if not args.resume:
            historical.write_json(saved_recipe, recipe)
        # The archived S15 wrapper installs its split Adam proxy before calling
        # the optimizer. Pass that exact proxy into the checkpointable copy.
        ppo.__globals__['optax'] = runner.train.optax
        return ppo(**kwargs, s19_restore=saved, s19_commit=store.save)

    def write_robustness(path, rows):
        temporary = path.with_suffix('.tmp')
        write_csv(temporary, rows)
        temporary.replace(path)

    run_s05, _ = instrument(runner.main, (
        ('args.output.mkdir(parents=True, exist_ok=False)', 'args.output.mkdir(parents=True, exist_ok=resume)'),
        ('assert jax.default_backend() == "gpu", "Use the authorized host GPU execution environment"',
         'assert jax.default_backend() == "cpu", "Use the S19 CPU reproduction environment"'),
        ('sources.mkdir()', 'sources.mkdir(exist_ok=resume)'),
        ('    rows = []\n', '    rows = records("metrics.csv")\n'),
        ('    def callback(step, _policy, current):\n',
         '    def callback(step, _policy, current):\n'
         '        if rows and rows[-1]["step"] == int(step):\n            return\n'),
        ('directory.mkdir(exist_ok=False)', 'directory.mkdir(exist_ok=True)'),
        ('        with (args.output / "metrics.csv").open("w") as handle:\n',
         '        temporary = args.output / "metrics.tmp"\n        with temporary.open("w") as handle:\n'),
        ('        print(json.dumps(row), flush=True)\n',
         '        temporary.replace(args.output / "metrics.csv")\n        print(json.dumps(row), flush=True)\n'),
    ), resume=args.resume, records=records)
    run_s15, _ = instrument(historical.main, (
        ('runner.ROOT/"artifacts/orca_benchmark_suite/S15"', 'destination'),
        ('if output.exists() or "--checkpoint" in rest:', 'if (output.exists() and not resume) or "--checkpoint" in rest:'),
        ('initial_dir.mkdir(parents=True, exist_ok=False)', 'initial_dir.mkdir(parents=True, exist_ok=resume)'),
        ('    rows = []\n', '    rows = records("robustness_metrics.csv")\n'),
        ('    def train(*values, **kwargs):\n        nominal = kwargs["environment"]\n        env = make_env(',
         '    def train(*values, **kwargs):\n        nominal = kwargs["environment"]\n        env = make_training_env('),
        ('        config["s15"] = metadata\n',
         '        config["s15"] = metadata\n'
         '        if random_push is not None:\n'
         '            config["random_push"] = random_push\n'
         '            write_json(output/"random_push_config.json", random_push)\n'),
        ('            original_callback(step, policy, params)\n',
         '            original_callback(step, policy, params)\n'
         '            if rows and rows[-1]["step"] == int(step):\n                return\n'),
    ), destination=DESTINATION, resume=args.resume, records=records, write_csv=write_robustness,
        make_training_env=make_training_env, random_push=random_push)

    def run_base_entry():
        run_s05.__globals__.update(OrcaS05Grasp=runner.OrcaS05Grasp, evaluator=runner.evaluator,
                                   dataset_arrays=runner.dataset_arrays, initialize_matched=runner.initialize_matched)
        run_s05()

    if curriculum:
        curriculum_entry, _ = instrument(curriculum_study.main, (
            ('        rows = []\n', '        rows = records("stage_diagnostic.csv")\n'),
            ('            original_callback(step, policy, params)\n',
             '            original_callback(step, policy, params)\n'
             '            if rows and rows[-1]["step"] == int(step):\n                return\n'),
        ), records=records, write_csv=write_robustness)

    def run_curriculum_stage():
        run_s15.__globals__['make_env'] = historical.make_env
        run_s15.__globals__['make_training_env'] = historical.make_env
        run_s15()

    if jax.default_backend() != 'cpu':
        raise RuntimeError('Use the archived CPU reproduction interpreter')
    with (patch.object(runner, 'main', run_base_entry), patch.object(runner.train, 'train', train_on_cpu),
          patch.object(sys, 'argv', [sys.argv[0], *archived])):
        if curriculum_entry is not None:
            with patch.object(historical, 'main', run_curriculum_stage):
                curriculum_entry(allow_residual=True, geometry_input=CONTACT_INPUT)
        elif transition is not None:
            transition.main(run_s15)
        else:
            run_s15()
    nominal, push = [json.loads((output/'summary.json').read_text())['rows'],
                     read_rows(output/'robustness_metrics.csv', float('inf'))]
    steps = [row['step'] for row in nominal]
    if steps != [row['step'] for row in push] or steps[-1] != int(runner_args[runner_args.index('--steps')+1]):
        raise RuntimeError('Missing nominal or push checkpoints')
    if curriculum and steps != [row['step'] for row in read_rows(output/'stage_diagnostic.csv', float('inf'))]:
        raise RuntimeError('Missing historical reset-domain checkpoints')


if __name__ == '__main__':
    main()
