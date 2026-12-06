"""Compare S09 nominal and recovery supervision with the same archived PPO recipe."""

from argparse import ArgumentParser

import numpy as np

from report_s19_cube import paired
from s19_pose_report_history import freeze_pose_report_sidecar
import run_s09_study as study
from run_s19_pose_matrix import ROOT, STEPS, audit, digest, freeze, load, script, training_evidence


ROOT_S09 = ROOT / 'S19/S09'
OUTPUT = ROOT_S09 / 'mapping_ablation'
FIT = ROOT_S09 / 'map_R1/fit.json'
MODES = ('nominal', 'recovery')


def check_mapping():
    fit = load(FIT)
    bank = {}
    for mode in MODES:
        path = FIT.with_name(f'{mode}_reference.npz')
        bound = fit['methods'][mode]
        if digest(path) != bound['sha256']:
            raise ValueError(f'S09 reference changed: {path}')
        with np.load(path, allow_pickle=False) as data:
            bank[mode] = data['ctrl']
        if len(bound['candidate_ids']) != len(bank[mode]):
            raise ValueError(f'S09 candidate IDs and reference bank disagree: {path}')
    nominal, recovery = (bank[mode] for mode in MODES)
    changed = [i for i, (a, b) in enumerate(zip(nominal, recovery, strict=True))
               if not np.array_equal(a, b)]
    if not changed or not np.isfinite(nominal).all() or not np.isfinite(recovery).all():
        raise ValueError('S09 requires distinct, finite nominal and recovery trajectories')
    return fit, changed


def effects_by_template(heldout, recovery, nominal, strata, changed):
    result = {}
    for stratum in strata:
        by_budget = {}
        for step in STEPS:
            def episodes(run):
                path = heldout/run.name/stratum/f'step_{step:09d}.json'
                return {row['seed']: row for row in load(path)['episodes']}

            mapped, control = episodes(recovery), episodes(nominal)
            if {seed: row['selected_reference'] for seed, row in mapped.items()} != {
                    seed: row['selected_reference'] for seed, row in control.items()}:
                raise ValueError(f'S09 reference assignment changed for a paired reset: {stratum}/{step}')
            buckets = dict(changed=[], unchanged=[])
            for seed, row in mapped.items():
                bucket = 'changed' if row['selected_reference'] in changed else 'unchanged'
                buckets[bucket].append(seed)
            by_budget[step] = {name: paired({seed: mapped[seed]['success30'] for seed in cases},
                                           {seed: control[seed]['success30'] for seed in cases})
                               for name, cases in buckets.items() if cases}
        result[stratum] = by_budget
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=study.SEEDS, default=study.SEEDS[0])
    parser.add_argument('--stage', choices=('audit', 'train', 'replay'), required=True)
    parser.add_argument('--strata', nargs='+', choices=tuple(study.STRATA), help='Replay a subset before the full panel')
    args = parser.parse_args()
    protocol = study.check_protocol()
    strata = args.strata or list(protocol['test_strata'])
    if args.strata and (args.stage != 'replay' or len(set(strata)) != len(strata)):
        parser.error('--strata is only available on replay and must contain distinct strata')
    fit, changed = check_mapping()
    jobs = {path.name: (path, command, budget) for path, command, budget in study.jobs('train', protocol)}
    original, options, budget = jobs[f'residual_s{args.seed}']
    if budget != STEPS[-1]:
        raise ValueError('The nominal arm must use the original S09 PPO budget')
    binding = dict(archive_sha256=digest(ROOT/'S09/protocol.json'), fit_sha256=digest(FIT),
                   changed_orientation_templates=changed, train_seeds=study.SEEDS,
                   checkpoints=STEPS, strata=protocol['test_strata'],
                   reference_sha256={mode: fit['methods'][mode]['sha256'] for mode in MODES})
    freeze(OUTPUT/'protocol.json', binding)
    print('S09 matched mapping preflight', args.seed, changed, flush=True)
    if args.stage == 'audit':
        return

    nominal = OUTPUT/'train'/f'nominal_s{args.seed}'
    if args.seed == study.SEEDS[0]:
        recovery = ROOT_S09/f'recovery_s{args.seed}'
        heldout = ROOT_S09/'heldout_curves'
    else:
        recovery = ROOT_S09/'formal/train'/f'recovery_R1_s{args.seed}'
        heldout = ROOT_S09/'formal/heldout'
    if args.stage == 'train' and not (nominal/'summary.json').is_file():
        nominal.parent.mkdir(parents=True, exist_ok=True)
        options = options[2:]
        options[options.index('--output')+1] = str(nominal)
        resume = ('--resume',) if (nominal/'s19_resume.json').is_file() else ()
        script('train_s19_pose.py', '--task', 'S09', '--fit', FIT, '--map-mode', 'nominal',
               *resume, *options, '--allow-cpu', log=nominal.with_suffix('.log'))

    historical = load(original/'run_config.json')
    for mode, path in zip(MODES, (nominal, recovery), strict=True):
        mapping = load(path/'s19_mapping.json')
        if (mapping['mode'] != mode or mapping['fit_sha256'] != binding['fit_sha256']
                or mapping['mapped_reference_sha256'] != binding['reference_sha256'][mode]):
            raise ValueError(f'Does not match the frozen {mode} arm: {path}')
        result = training_evidence(path, historical, protocol['development_seeds'], cpu=True)
        freeze(OUTPUT/f'{mode}_s{args.seed}_training.json', result)
    if args.stage == 'train':
        return

    script('evaluate_s19_pose.py', '--task', 'S09', '--strata', *strata, '--steps', *STEPS,
           '--verify-archived-resets', '--output', heldout, '--run', nominal)
    report = audit(heldout, 'S09', [recovery.name, nominal.name], strata)
    report['effects_by_template'] = effects_by_template(heldout, recovery, nominal, strata, changed)
    suffix = '' if set(strata) == set(protocol['test_strata']) else '_'+'_'.join(strata)
    output = OUTPUT/f'paired_s{args.seed}{suffix}.json'
    published = {
        'paired_s9101.json': 'fa5a6a31991eda2217ce64d9963ef7f50ff4d4672a8753166a0ea79e0e82c24f',
        'paired_s9101_uniform.json': '36bc2c538e336dccea987eb2a5a6af302faf9222cbc825c3df716e1d4b7d7bdc',
    }
    if output.name in published and output.is_file() and digest(output) == published[output.name]:
        freeze_pose_report_sidecar(output, report, published[output.name])
    else:
        freeze(output, report)


if __name__ == '__main__':
    main()
