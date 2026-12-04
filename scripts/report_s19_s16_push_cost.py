"""Compare complete holding with and without the S16 single-push disturbance."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

from run_s19_s16_curriculum import rows_for


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'artifacts/orca_benchmark_suite/S19/S15/S16_repeats/open_holdout'
STUDY = ROOT/'artifacts/orca_benchmark_suite/S15/F01_registered/protocol.json'
STEP = 10240
ARMS = ('residual', 'recovery')
SERIES = {'open': 'Open-start control', 'curriculum': 'Curriculum'}
PHASE_STEPS = 20480


def read(path):
    data = path.read_bytes()
    return json.loads(data), sha256(data).hexdigest()


def outcomes(values):
    sample = Random(711)
    n = len(values)
    bootstrap = sorted(sum(sample.choices(values, k=n))/n for _ in range(5000))
    return dict(mean=sum(values)/n, case_bootstrap_95=[bootstrap[124], bootstrap[4874]])


def source_run(arm, series, phase=1):
    run = rows_for(SERIES[series])[phase-1]['run']
    return BASE.parent/arm/run


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def load_panel(arm, series, condition, seeds, step=STEP, phase=1):
    root = BASE/arm/series/f'p{phase}'/condition/f'step_{step:09d}'
    path = root/'episodes.json'
    if not path.is_file():
        path = root/'replay_progress.json'
    panel, fingerprint = read(path)
    binding = panel['binding']
    count = len(panel['episodes'])
    run = source_run(arm, series, phase)
    if (binding['seeds'] != seeds or binding['condition'] != condition or not binding['standard_open_reset']
            or binding['source_sha256'] != file_sha(ROOT/'scripts'/'evaluate_s19_s16_curriculum.py')
            or binding['run_config_sha256'] != file_sha(run/'run_config.json')
            or binding['checkpoint_sha256'] != file_sha(run/f'step_{step:09d}'/'params.pkl')
            or binding['backend'] != 'cpu' or len(panel['initial_qpos']) != count
            or [row['seed'] for row in panel['episodes']] != seeds[:count]
            or any(type(row['success30']) is not bool for row in panel['episodes'])):
        raise ValueError(f'Wrong S16 replay protocol at {path}')
    return panel, dict(path=str(path.relative_to(BASE)), sha256=fingerprint)


def shared_zero(seeds, anchor):
    zero_scores, sources, weights = {}, {}, set()
    for arm in ARMS:
        inputs = []
        for series in SERIES:
            run = source_run(arm, series)
            config = read(run/'run_config.json')[0]
            weight = file_sha(run/'step_000000000'/'params.pkl')
            inputs.append((weight, config['model_sha256'], config['reference_sha256']))
            weights.add(weight)
        if inputs[0] != inputs[1]:
            raise ValueError(f'S16 {arm} cannot share its zero PPO result across curricula')
        zero_scores[arm] = {}
        sources[arm] = {}
        for condition in ('nominal', 'push960'):
            panel, source = load_panel(arm, 'curriculum', condition, seeds, step=0)
            if panel['initial_qpos'][:len(anchor)] != anchor:
                raise ValueError(f'Shared S16 zero result has different initial states for {arm}/{condition}')
            zero_scores[arm][condition] = [int(row['success30']) for row in panel['episodes'][:len(anchor)]]
            sources[arm][condition] = source
    if len(weights) != 1:
        raise ValueError('S16 mapping comparison requires the original shared zero-step network')
    return zero_scores, sources, weights.pop()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--phase', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--step', type=int, choices=(10240, PHASE_STEPS), default=STEP)
    parser.add_argument('--series', choices=tuple(SERIES),
                        help='Limit the comparison to one verified training schedule')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    schedules = (args.series,) if args.series else SERIES
    seeds = read(STUDY)[0]['heldout_seeds']
    panels = {(arm, series, condition): load_panel(arm, series, condition, seeds, args.step, args.phase)
              for arm in ARMS for series in schedules for condition in ('nominal', 'push960')}
    count = min(len(panel['episodes']) for panel, _ in panels.values())
    anchor = next(iter(panels.values()))[0]['initial_qpos'][:count]
    series_outcome = {}
    arms = {}
    for arm in ARMS:
        for series in schedules:
            (normal, normal_source), (push, push_source) = (panels[arm, series, name]
                                                           for name in ('nominal', 'push960'))
            if normal['initial_qpos'][:count] != anchor or push['initial_qpos'][:count] != anchor:
                raise ValueError(f'Different initial states for S16 {arm}/{series}')
            if {k:v for k,v in normal['binding'].items() if k != 'condition'} != {
                    k:v for k,v in push['binding'].items() if k != 'condition'}:
                raise ValueError(f'Different checkpoint for the paired S16 disturbance {arm}/{series}')
            names = 'nominal', 'push960'
            success = {name: [int(row['success30']) for row in panel['episodes'][:count]]
                       for name, panel in zip(names, (normal, push), strict=True)}
            series_outcome[arm, series] = success
            change = [b-a for a,b in zip(success['nominal'], success['push960'], strict=True)]
            arms[f'{arm}/{series}'] = dict(successes={name: sum(success[name]) for name in names},
                                           retained=sum(a and b for a,b in zip(*success.values(), strict=True)),
                                           push_minus_nominal=outcomes(change),
                                           nominal_source=normal_source, pushed_source=push_source)
    zero, zero_sources, zero_weight = shared_zero(seeds, anchor)
    zero_push = [a-b for a,b in zip(zero['recovery']['push960'], zero['residual']['push960'], strict=True)]
    zero_nominal = [a-b for a,b in zip(zero['recovery']['nominal'], zero['residual']['nominal'], strict=True)]
    zero_push_specific = [push-normal for push,normal in zip(zero_push, zero_nominal, strict=True)]
    effects = {}
    for series in schedules:
        left, right = (series_outcome[arm, series] for arm in ('recovery', 'residual'))
        push_diff = [a-b for a,b in zip(left['push960'], right['push960'], strict=True)]
        nominal_diff = [a-b for a,b in zip(left['nominal'], right['nominal'], strict=True)]
        push_specific = [push-normal for push,normal in zip(push_diff, nominal_diff, strict=True)]
        effects[series] = dict(nominal_advantage=outcomes(nominal_diff),
                               push_advantage=outcomes(push_diff),
                               push_advantage_after_subtracting_zero=outcomes([end-start for end,start in zip(
                                   push_diff, zero_push, strict=True)]),
                               additional_advantage_under_push=outcomes(push_specific),
                               additional_advantage_under_push_after_subtracting_zero=outcomes(
                                   [end-start for end,start in zip(push_specific, zero_push_specific, strict=True)]))
    cumulative = (args.phase-1)*PHASE_STEPS+args.step
    record = dict(training_seed=170101, phase=args.phase, step=args.step, cumulative_steps=cumulative, metric='success30',
                  cases=count, total_registered_cases=len(seeds), matched_initial_states=True,
                  seeds=seeds[:count], by_arm=arms, mapping_effect_by_curriculum=effects,
                  zero=dict(shared_weight_sha256=zero_weight, sources=zero_sources, push_advantage=outcomes(zero_push),
                            additional_advantage_under_push=outcomes(zero_push_specific),
                            successes={arm: {name: sum(values) for name, values in rows.items()}
                                       for arm, rows in zero.items()}))
    name = ('S16_phase1_open_push_cost.json' if (args.phase, args.step) == (1, STEP)
            else f'S16_phase{args.phase}_open_push_cost_{args.step}.json')
    if args.series:
        name = name.removesuffix('.json')+f'_{args.series}_only.json'
    output = args.output or BASE/name
    with NamedTemporaryFile(mode='w', dir=output.parent, prefix=f'.{output.name}.', delete=False) as file:
        file.write(json.dumps(record, indent=2)+'\n')
    Path(file.name).replace(output)
    print(f'S16 matched push cost at {cumulative} steps uses {count}/{len(seeds)} open initial states')


if __name__ == '__main__':
    main()
