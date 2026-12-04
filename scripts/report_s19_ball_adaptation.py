"""Measure when the second S17 PPO changes the command or a held-out outcome."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from report_s19_ball import OUTCOMES, archived_cases, digest, read_cases
from report_s19_cube import paired
from run_s19_ball_matrix import REFERENCE
from run_s19_guidance_history import read, save
from s17_formal_control import (BASE_STEPS, DEV_SEEDS, GATE_EARLIEST, GATE_SPEED, MATERIALS, PUSH_STEPS,
                                REPLICATES, RESIDUAL_BOUND, TEACHER_SEEDS)


def compare(before, after):
    scores = {}
    for field in OUTCOMES:
        old = {row['seed']: int(row[field]) for row in before}
        new = {row['seed']: int(row[field]) for row in after}
        scores[field] = dict(before=sum(old.values()), after=sum(new.values()), **paired(new, old))
    diagnostics = dict(gate_enabled=[], requested_control=[], saturated=[], failure_before_gate=[],
                       failed_without_gate=[], failed_with_gate=[])
    for row in after:
        seed = row['seed']
        enabled = row['gate_frames'] > 0
        request, realized = row['requested_max_rad'], row['realized_max_rad']
        if not (0 <= realized <= request + 1e-6 and 0 <= request <= RESIDUAL_BOUND + 1e-6) or (not enabled and request):
            raise ValueError(f'Invalid motion-gated residual at seed {seed}')
        if enabled:
            diagnostics['gate_enabled'].append(seed)
        if request > 0:
            diagnostics['requested_control'].append(seed)
        if row['saturated_fraction'] > 0:
            diagnostics['saturated'].append(seed)
        if not row['delivery']:
            diagnostics['failed_with_gate' if enabled else 'failed_without_gate'].append(seed)
            if row['simulated_sec'] < GATE_EARLIEST:
                diagnostics['failure_before_gate'].append(seed)
    return dict(outcomes=scores, gate_counts={k:len(v) for k,v in diagnostics.items()},
                gate_cases=diagnostics, requested_max_rad=max(row['requested_max_rad'] for row in after),
                realized_max_rad=max(row['realized_max_rad'] for row in after),
                terminal_hold_delta_sec=[b['terminal_hold_sec']-a['terminal_hold_sec']
                                         for a,b in zip(before,after,strict=True)])


def stage_curve(evaluation, trained, seeds):
    protocol = read(evaluation/'protocol.json')
    mapping = read(trained/'s19_mapping.json')
    config = read(trained/'config.json')
    parent = Path(config['parent'])
    if (digest(parent) != mapping['parent_sha256'] or mapping != protocol['mapping']
            or seeds != protocol['seeds'] or protocol['steps'][0] != 0
            or protocol['steps'][-1] != PUSH_STEPS or config['steps'] != PUSH_STEPS):
        raise ValueError(f'Unbound adaptation protocol at {evaluation}')
    for step in protocol['steps']:
        if digest(trained/f'step_{step:09d}'/'params.pkl') != protocol['checkpoint_sha256'][str(step)]:
            raise ValueError(f'Unbound adaptation weight at {trained}, step {step}')
    panels = len(protocol['steps'])*len(protocol['conditions'])
    if read(evaluation/'complete.json') != dict(results=panels, episodes=panels*len(seeds)):
        raise ValueError(f'Invalid completed panel count at {evaluation}')
    return protocol, parent, adaptation_curves(evaluation, protocol, seeds)


def adaptation_curves(evaluation, protocol, seeds):
    def panel(step, condition):
        return read_cases(evaluation/f'step_{step:09d}'/condition/'episodes.json',seeds)

    scores = {}
    for condition in protocol['conditions']:
        before = panel(0, condition)
        if any(row['requested_max_rad'] for row in before):
            raise ValueError(f'Nonzero initial adaptation at {evaluation}/{condition}')
        scores[condition] = {step:compare(before,panel(step,condition)) for step in protocol['steps']}
    return scores


def low_friction(material_dir, key, parent, checkpoint, seeds, reference_protocol):
    material = material_dir.name
    trained = material_dir/key
    base_dir = material_dir.parent/'effective_friction'/material/key.replace('_adapt','_base')
    adapt_dir = material_dir.parent/'effective_friction'/material/key
    if not all((path/'comparison.json').is_file() for path in (base_dir, adapt_dir)):
        return None
    bp, ap = (read(path/'protocol.json') for path in (base_dir,adapt_dir))
    if (bp['checkpoint_sha256'] != digest(parent) or ap['parent_sha256'] != bp['checkpoint_sha256']
            or ap['checkpoint_sha256'] != digest(checkpoint) or bp['mapping'] != ap['mapping']
            or ap['mapping'] != read(trained/'s19_mapping.json')['mapping']
            or any(p['seeds'] != seeds or p['source_protocol_sha256'] != reference_protocol for p in (bp,ap))):
        raise ValueError(f'Mismatched low friction policy at {adapt_dir}')
    before, after = (read_cases(path/'episodes.json',seeds) for path in (base_dir,adapt_dir))
    return compare(before,after)


def motion_gate_intervention(root, paired_policies, formal_seeds):
    conditions = ('nominal', 'single', 'compound')
    interventions = {}
    for repeat, (parent, checkpoint, protocol) in paired_policies.items():
        path = root/'soft'/f'motion_gate_diagnostic_s{repeat}.json'
        if not path.is_file():
            continue
        probe = read(path)
        if not probe.get('complete'):
            continue
        spec = probe['protocol']
        seeds = spec['seeds']
        mapping = protocol['mapping']
        if (spec['checkpoint_sha256'] != digest(checkpoint) or spec['parent_sha256'] != digest(parent)
                or spec['plan_sha256'] != mapping['source_sha256'] or spec['mapping'] != mapping
                or spec['earliest_sec'] != GATE_EARLIEST
                or spec['motion_speed_m_s'] != {'registered': GATE_SPEED, 'lower_motion_threshold': .010}
                or spec['conditions'] != list(conditions) or seeds != list(range(176300, 176306))
                or set(seeds).intersection((*formal_seeds, *DEV_SEEDS, *TEACHER_SEEDS))):
            raise ValueError(f'Motion gate comparison is not bound to the frozen policy at {path}')
        panels = {}
        for condition in conditions:
            group = probe['cases'][condition]
            before, after = (group[key] for key in ('registered', 'lower_motion_threshold'))
            if any([row['seed'] for row in episodes] != seeds for episodes in (before, after)):
                raise ValueError(f'Unexpected diagnostic initial states at {path}/{condition}')
            outcomes = compare(before, after)
            before_enabled = {row['seed'] for row in before if row['gate_frames'] > 0}
            after_enabled = set(outcomes['gate_cases']['gate_enabled'])
            if not before_enabled <= after_enabled:
                raise ValueError(f'Lower threshold suppressed a previously enabled gate at {path}/{condition}')
            outcomes['gate_enabled_before'] = len(before_enabled)
            outcomes['newly_enabled_cases'] = sorted(after_enabled-before_enabled)
            outcomes['requested_max_rad_before'] = max(row['requested_max_rad'] for row in before)
            for field in ('delivery', 'sustained', 'full_quality'):
                original = probe['comparisons'][condition][field]
                observed = outcomes['outcomes'][field]
                if (original['registered_success'] != observed['before']
                        or original['lower_gate_success'] != observed['after']
                        or any(original[key] != observed[key] for key in ('gained', 'lost'))):
                    raise ValueError(f'Diagnostic paired outcomes changed at {path}/{condition}')
            panels[condition] = outcomes
        interventions[repeat] = dict(source_sha256=digest(path), protocol=spec, panels=panels)
    return interventions


def motion_gain_intervention(root, verified_gates):
    interventions = {}
    for repeat, gate in verified_gates.items():
        directory = root/'soft'
        path = directory/f'motion_gate_gain_diagnostic_s{repeat}.json'
        if not path.is_file():
            continue
        probe = read(path)
        if not probe.get('complete'):
            continue
        conditions = ('single', 'compound')
        expected = dict(motion_gate_protocol=gate['protocol'], baseline_sha256=gate['source_sha256'],
                        conditions=list(conditions), residual_bound_rad=RESIDUAL_BOUND,
                        motion_speed_m_s=gate['protocol']['motion_speed_m_s']['lower_motion_threshold'],
                        gain_multiplier=4.0)
        if probe['protocol'] != expected:
            raise ValueError(f'Motion gain comparison changed the baseline or limits at {path}')
        baseline_path = directory/f'motion_gate_diagnostic_s{repeat}.json'
        baseline = read(baseline_path)
        panels = {}
        for condition in conditions:
            before = baseline['cases'][condition]['lower_motion_threshold']
            after = probe['cases'][condition]
            if [row['seed'] for row in after] != gate['protocol']['seeds']:
                raise ValueError(f'Gain comparison did not replay the matched initial states at {path}/{condition}')
            result = compare(before, after)
            claimed = probe['comparisons'][condition]
            for field, outcome in result['outcomes'].items():
                summary = claimed['outcomes'][field]
                if ((summary['unit_gain_success'], summary['amplified_success']) != (outcome['before'], outcome['after'])
                        or any(summary[key] != outcome[key] for key in ('gained', 'lost'))):
                    raise ValueError(f'Motion gain outcome differs from episode evidence at {path}/{condition}')
            result['requested_max_rad_before'] = max(row['requested_max_rad'] for row in before)
            if (claimed['terminal_hold_delta_sec'] != result['terminal_hold_delta_sec']
                    or claimed['request_peak_rad'] != [result['requested_max_rad_before'], result['requested_max_rad']]):
                raise ValueError(f'Motion gain action or hold diagnostic differs at {path}/{condition}')
            panels[condition] = result
        interventions[repeat] = dict(source_sha256=digest(path), protocol=expected, panels=panels)
    return interventions


def hold_tail_intervention(root, verified_gates):
    results = {}
    for repeat, gate in verified_gates.items():
        directory = root/'soft'
        path = directory/f'motion_gate_hold_tail_s{repeat}.json'
        if not path.is_file():
            continue
        probe = read(path)
        if not probe.get('complete'):
            continue
        baseline = read(directory/f'motion_gate_diagnostic_s{repeat}.json')['cases']['single']['lower_motion_threshold']
        passing_control = next(row['seed'] for row in baseline if row['delivery'])
        selected = [row for row in baseline if not row['delivery'] or row['seed'] == passing_control]
        expected = dict(motion_gate_protocol=gate['protocol'], baseline_sha256=gate['source_sha256'],
                        original_end_sec=9.05, extended_end_sec=9.30, observation_end_sec=9.05,
                        condition='single', selected_seeds=[row['seed'] for row in selected])
        cases = probe['cases']
        if probe['protocol'] != expected or [row['seed'] for row in cases] != expected['selected_seeds']:
            raise ValueError(f'The hold-tail replay changed cases or the original observation clock at {path}')
        for old, observed in zip(selected, cases, strict=True):
            prefix = observed['original_window']
            fields = (*OUTCOMES, 'simulated_sec', 'terminal_hold_sec', 'final_center_m', 'events')
            if (any(prefix[field] != old[field] for field in fields)
                    or prefix['max_strain'] != old['peak_strain']):
                raise ValueError(f'Hold-tail replay differs inside the original window at {path}/{old["seed"]}')
        results[repeat] = dict(source_sha256=digest(path), protocol=expected, panels=compare(selected, cases))
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = read(REFERENCE/'protocol.json')
    seeds = manifest['heldout']
    sources = read(REFERENCE/'analysis/results.json')['sources']
    friction_sha = digest(REFERENCE/'effective_friction_protocol.json')
    result = dict(seeds=seeds, gate_earliest_sec=GATE_EARLIEST, residual_bound_rad=RESIDUAL_BOUND, materials={})
    soft_policies = {}
    for material in MATERIALS:
        history = REFERENCE/material
        path = args.root/material
        finished = {}
        for repeat in REPLICATES:
            key = f'recovery_s{repeat}_adapt'
            evaluation, trained = path/f'heldout_{key}', path/key
            if not (evaluation/'complete.json').is_file():
                continue
            protocol, parent, curves = stage_curve(evaluation, trained, seeds)
            checkpoint = trained/f'step_{PUSH_STEPS:09d}'/'params.pkl'
            if parent.resolve() != (path/f'recovery_s{repeat}_base'/f'step_{BASE_STEPS:09d}'/'params.pkl').resolve():
                raise ValueError(f'Unexpected base stage for {trained}')
            native = f'residual_s{repeat}_adapt'
            original = {}
            for condition in protocol['conditions']:
                before = archived_cases(history,sources[material],native,0,condition,seeds)
                after = archived_cases(history,sources[material],native,PUSH_STEPS,condition,seeds)
                if before is not None and after is not None:
                    original[condition] = compare(before,after)
            finished[repeat] = dict(ordinary_friction=curves,
                                    archived_ordinary_friction_terminal=original,
                                    effective_friction=low_friction(path,key,parent,checkpoint,seeds,friction_sha))
            if material == 'soft':
                soft_policies[repeat] = (parent, checkpoint, protocol)
        result['materials'][material] = dict(completed_repeats=finished,
                                             pending_repeats=[n for n in REPLICATES if n not in finished])
    gates = motion_gate_intervention(args.root, soft_policies, seeds)
    result['soft_motion_gate_intervention'] = gates
    result['soft_motion_gain_intervention'] = motion_gain_intervention(args.root, gates)
    result['soft_hold_tail_intervention'] = hold_tail_intervention(args.root, gates)
    save(args.output,result)


if __name__ == '__main__':
    main()
