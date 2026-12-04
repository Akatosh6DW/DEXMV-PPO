"""Test S17 motion-gate sensitivity with the trained policies held fixed."""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluate_s19_ball import PLAN, WORKER, digest
import probe_s17_ball as ball_probe
from probe_s17_ball import save_json
from report_s19_cube import paired
from run_s19_guidance_history import read
from s17_formal_replay import load_layers
from s19_ball_worker import make_sim, mapped_evaluate
import s17_ball as ball
import s17_formal_control as control
import s17_formal_replay as replay


SEEDS = tuple(range(176300,176306))
GATES = {'registered': control.GATE_SPEED, 'lower_motion_threshold': .010}
CONDITIONS = ('nominal', 'single', 'compound')
PERTURBATIONS = ('single', 'compound')
GAIN_MULTIPLIER = 4.0
OUTCOMES = ('delivery', 'sustained', 'strict_hold', 'full_quality', 'numerical_ok')
HOLD_TAIL_SEC = .25


def save_progress(path, value):
    temporary = path.with_suffix('.tmp')
    save_json(temporary,value)
    temporary.replace(path)


def compare(left, right, outcome):
    a = {row['seed']:int(row[outcome]) for row in left}
    b = {row['seed']:int(row[outcome]) for row in right}
    return dict(paired(a,b), lower_gate_success=sum(a.values()), registered_success=sum(b.values()))


def replay_case(seed, condition, mapping, config, layers, preceding):
    task = (str(PLAN), 'soft', condition, 'residual', layers, preceding, seed,
            False, config['incremental'], config['course'], False)
    row, _ = mapped_evaluate(task, mapping['mapping'])
    if row['seed'] != seed or row['requested_max_rad'] > control.RESIDUAL_BOUND+1e-6:
        raise ValueError('Unexpected diagnostic episode or residual limit')
    return row


def probe_gain(output, baseline_path, protocol, mapping, config, layers, preceding):
    baseline = read(baseline_path)
    if not baseline.get('complete') or baseline['protocol'] != protocol:
        raise ValueError('Amplification requires a completed matched motion-gate baseline')
    binding = dict(motion_gate_protocol=protocol, baseline_sha256=digest(baseline_path),
                   conditions=list(PERTURBATIONS), residual_bound_rad=control.RESIDUAL_BOUND,
                   motion_speed_m_s=GATES['lower_motion_threshold'], gain_multiplier=GAIN_MULTIPLIER)
    result = read(output) if output.is_file() else dict(protocol=binding, cases={})
    if result['protocol'] != binding:
        raise ValueError('The diagnostic gain or baseline changed')

    def amplified(base, action, latch, scale):
        return control.compose(base, GAIN_MULTIPLIER*action, latch, scale)

    with patch.object(control, 'GATE_SPEED', binding['motion_speed_m_s']), patch.object(replay, 'compose', amplified):
        for condition in PERTURBATIONS:
            cases = result['cases'].setdefault(condition, [])
            reference = baseline['cases'][condition]['lower_motion_threshold']
            if ([row['seed'] for row in cases] != list(SEEDS[:len(cases)])
                    or [row['seed'] for row in reference] != list(SEEDS)):
                raise ValueError('Gain comparison requires the same diagnostic initial states')
            for seed in SEEDS[len(cases):]:
                cases.append(replay_case(seed, condition, mapping, config, layers, preceding))
                save_progress(output, result)
            print(condition, 'gain', GAIN_MULTIPLIER, 'delivery', sum(row['delivery'] for row in cases),
                  'sustained', sum(row['sustained'] for row in cases), flush=True)
    result['comparisons'] = {}
    for condition in PERTURBATIONS:
        reference = baseline['cases'][condition]['lower_motion_threshold']
        measured = result['cases'][condition]
        outcomes = {}
        for field in OUTCOMES:
            unit = {row['seed']: int(row[field]) for row in reference}
            boosted = {row['seed']: int(row[field]) for row in measured}
            outcomes[field] = dict(unit_gain_success=sum(unit.values()), amplified_success=sum(boosted.values()),
                                   **paired(boosted, unit))
        result['comparisons'][condition] = dict(outcomes=outcomes,
            terminal_hold_delta_sec=[new['terminal_hold_sec']-old['terminal_hold_sec']
                                     for old, new in zip(reference, measured, strict=True)],
            request_peak_rad=[max(row['requested_max_rad'] for row in entries) for entries in (reference, measured)])
    result['complete'] = True
    save_progress(output, result)


def probe_hold_tail(output, baseline_path, protocol, mapping, config, layers, preceding):
    baseline = read(baseline_path)
    if not baseline.get('complete') or baseline['protocol'] != protocol:
        raise ValueError('The hold-tail probe requires the completed matched motion-gate baseline')
    reference = baseline['cases']['single']['lower_motion_threshold']
    control_case = next(row for row in reference if row['delivery'])
    selected = [row for row in reference if row is control_case or not row['delivery']]
    end = ball.END_SEC
    extended = end+HOLD_TAIL_SEC
    ticks = round(end/ball.DT)
    binding = dict(motion_gate_protocol=protocol, baseline_sha256=digest(baseline_path),
                   original_end_sec=end, extended_end_sec=extended, observation_end_sec=end,
                   condition='single', selected_seeds=[row['seed'] for row in selected])
    result = read(output) if output.is_file() else dict(protocol=binding, cases=[])
    cases = result['cases']
    if result['protocol'] != binding or [row['seed'] for row in cases] != binding['selected_seeds'][:len(cases)]:
        raise ValueError('The stored hold-tail replay uses different diagnostic conditions')

    def scored(rows, pulses):
        prefix = rows[:ticks]
        nominal = control.grade(prefix, pulses)
        nominal.update(numerical_ok=prefix[-1]['numerical_ok'], simulated_sec=prefix[-1]['time'],
                       terminal_hold_sec=prefix[-1]['hold_sec'], final_center_m=prefix[-1]['center'].tolist(),
                       max_strain=max(row['strain'] for row in prefix))
        with patch.object(control, 'END_SEC', extended):
            return dict(control.grade(rows, pulses), original_window=nominal)

    key = (str(PLAN), 'soft', 'single')
    with patch.object(ball, 'END_SEC', extended):
        sim = make_sim(ball_probe.load_plan(PLAN), replay.condition_args('soft', 'single'), mapping['mapping'])
    with (patch.dict(replay.SWEEP, {key: sim}), patch.object(replay, 'grade', scored),
          patch.object(ball_probe, 'END_SEC', extended), patch.object(control, 'GATE_SPEED', GATES['lower_motion_threshold'])):
        for recorded in selected[len(cases):]:
            row = replay_case(recorded['seed'], 'single', mapping, config, layers, preceding)
            prefix = row['original_window']
            fields = (*OUTCOMES, 'simulated_sec', 'terminal_hold_sec', 'events')
            if any(prefix[field] != recorded[field] for field in fields):
                raise ValueError(f'Extended replay changed the original-window score at {row["seed"]}')
            np.testing.assert_array_equal(prefix['final_center_m'], recorded['final_center_m'])
            np.testing.assert_equal(prefix['max_strain'], recorded['peak_strain'])
            cases.append(row)
            save_progress(output, result)
    result['complete'] = True
    save_progress(output, result)
    print('single hold tail', [(row['seed'], row['original_window']['delivery'], row['delivery'],
                               row['terminal_hold_sec']) for row in cases], flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    diagnostics = parser.add_mutually_exclusive_group()
    diagnostics.add_argument('--gain-baseline', type=Path,
                        help='Use a completed low-threshold replay as baseline for the bounded gain diagnostic')
    diagnostics.add_argument('--hold-tail-baseline', type=Path,
                             help='Use a completed low-threshold replay to test extra holding time after the original horizon')
    args = parser.parse_args()
    config, mapping = (read(args.run/name) for name in ('config.json', 's19_mapping.json'))
    parent = Path(config['parent'])
    weight = args.run/f'step_{control.PUSH_STEPS:09d}/params.pkl'
    heldout_protocol = read(args.run.with_name(f'heldout_{args.run.name}')/'protocol.json')
    if (config['material'] != 'soft' or config['method'] != 'residual' or config['course'] != 1.
            or config['steps'] != control.PUSH_STEPS or mapping != heldout_protocol['mapping']
            or mapping['source_sha256'] != digest(PLAN) or mapping['worker_sha256'] != digest(WORKER)
            or digest(parent) != mapping['parent_sha256']
            or digest(weight) != heldout_protocol['checkpoint_sha256'][str(control.PUSH_STEPS)]
            or set(SEEDS).intersection((*heldout_protocol['seeds'],*control.DEV_SEEDS,*control.TEACHER_SEEDS))):
        raise ValueError('Probe must use the frozen S17 soft adaptation policy and separate diagnostic resets')
    layers, preceding = load_layers(weight), load_layers(parent)
    protocol = dict(checkpoint_sha256=digest(weight), parent_sha256=digest(parent),
                    plan_sha256=digest(PLAN), motion_speed_m_s=GATES, earliest_sec=control.GATE_EARLIEST,
                    mapping=mapping, conditions=list(CONDITIONS), seeds=list(SEEDS))
    if args.gain_baseline:
        probe_gain(args.output, args.gain_baseline, protocol, mapping, config, layers, preceding)
        return
    if args.hold_tail_baseline:
        probe_hold_tail(args.output, args.hold_tail_baseline, protocol, mapping, config, layers, preceding)
        return
    if args.output.is_file():
        result = read(args.output)
        if result['protocol'] != protocol:
            raise ValueError('The diagnostic protocol changed')
    else:
        result = dict(protocol=protocol, cases={})
    for condition in CONDITIONS:
        panels = result['cases'].setdefault(condition,{})
        for gate, speed in GATES.items():
            cases = panels.setdefault(gate,[])
            if [row['seed'] for row in cases] != list(SEEDS[:len(cases)]):
                raise ValueError('Stored diagnostic seeds do not match the frozen sample')
            with patch.object(control,'GATE_SPEED',speed):
                for seed in SEEDS[len(cases):]:
                    cases.append(replay_case(seed, condition, mapping, config, layers, preceding))
                    save_progress(args.output,result)
            print(condition,gate,'active',sum(row['gate_frames']>0 for row in cases),'delivery',
                  sum(row['delivery'] for row in cases),'sustained',sum(row['sustained'] for row in cases),flush=True)
    result['comparisons'] = {condition:{key:compare(panels['lower_motion_threshold'],panels['registered'],key)
                                        for key in ('delivery','sustained','full_quality')}
                             for condition, panels in result['cases'].items()}
    result['complete'] = True
    save_progress(args.output,result)


if __name__ == '__main__':
    main()
