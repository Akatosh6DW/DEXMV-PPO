"""Continue a registered historical pad-grasp mapping from its saved label bank."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import time_ns

from fit_s19_cube_retarget import read_bank
from run_s19_pad_history import ROOT, SUITE, digest, mapped_reference, prepare_labels, read, run, save


def registered_inputs(history, key):
    inventory = read(history/'pad_history_mapping_reuse_20261128.json')
    (task, entry), = [(task, group['bindings'][key]) for task, group in inventory.items()
                      if key in group['bindings']]
    output = SUITE/'S19'/task/'development_history'
    recipes = read(output/'archive.json')
    sources = [recipes[name] for name in entry['recipes'] if name in recipes]
    if not sources:
        raise ValueError(f'Missing frozen historical sources for mapping {key}')
    expected = entry['model_sha256'], entry['reference_sha256']
    for source in sources:
        inputs = Path(source['model']), Path(source['reference'])
        if tuple(digest(path) for path in inputs) != expected:
            raise ValueError(f'The registered pad inputs changed for mapping {key}')
    if sha256(':'.join(expected).encode()).hexdigest() != key:
        raise ValueError(f'Unexpected historical mapping key: {key}')
    return task, inputs, output/'mapping'/key, entry['recipes']


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('history', type=Path)
    parser.add_argument('--key', required=True)
    parser.add_argument('--labels-only', action='store_true')
    parser.add_argument('--staged-s05', action='store_true')
    parser.add_argument('--audit-only', action='store_true')
    parser.add_argument('--guard-s06', action='store_true')
    args = parser.parse_args()
    task, (model, reference), output, recipes = registered_inputs(args.history, args.key)
    if args.guard_s06 and (task != 'S06' or args.staged_s05):
        raise ValueError('The numerical branch guard is for S06')
    if args.staged_s05:
        proof = read(args.history/'split_label_production_20261128.json')
        collector = ROOT/'scripts/s19_cube_retarget.py'
        if (task != 'S05' or proof['comparison'] != 'exact' or len(proof['compared']) != 24
                or proof['executed_collector_sha256'] != digest(collector)):
            raise ValueError('Split S05 collection requires the qualified collector')
    counts = {}
    for split in ('train', 'valid'):
        template = read(output.parents[2]/f'labels_{split}'/'protocol.json')
        folder = output/split
        saved = folder/'protocol.json'
        if saved.is_file():
            observed = read(saved)
            expected = dict(template, model=str(model), reference=str(reference),
                            model_sha256=digest(model), reference_sha256=digest(reference))
            if dict(observed, collector_sha256=expected['collector_sha256']) != expected:
                raise ValueError(f'Existing pad-bank inputs changed: {folder}')
        if not args.audit_only:
            prepare_labels(task, model, reference, folder, template, None,
                           split_compilation=args.staged_s05 or (folder/'split_compilation.json').is_file(),
                           guard_s06=args.guard_s06)
        if (folder/'complete.json').is_file():
            rows = read_bank((folder,))
            expected = product(template['benchmarks'], template['candidate_ids'], template['force_n'], template['seeds'])
            actual = [(row['benchmark'], row['candidate'], row['force_n'], row['seed']) for row in rows]
            if actual != list(expected):
                raise ValueError(f'Historical label bank changed the registered cases: {folder}')
            counts[split] = len(rows)
        print(task, args.key, split, counts.get(split, 'pending'), flush=True)
    if not (args.labels_only or args.audit_only):
        fit_folder = output/'fit'
        if (args.staged_s05 or args.guard_s06) and not any(
                (fit_folder/name).is_file() for name in ('fit.json', 'reference_bank.json')):
            if args.staged_s05:
                fitter_proof = read(args.history/'split_fit_equivalence_20261128.json')
                if fitter_proof['fitter_sha256'] != digest(ROOT/'scripts/fit_s19_cube_retarget.py'):
                    raise ValueError('Split S05 fitting requires the qualified fitter')
            if fit_folder.exists():
                fit_folder.rename(fit_folder.with_name(f'fit.interrupted.{time_ns()}'))
            run('fit_s19_cube_retarget.py', '--task', task, '--model', model, '--reference', reference,
                '--output', fit_folder, '--train', output/'train', '--valid', output/'valid', '--phase', 'geometry')
        mapped, fit_hash = mapped_reference(task, model, reference, None)
        save(output/'verified_historical_mapping.json', dict(task=task, recipes=recipes,
             source_model_sha256=digest(model), source_reference_sha256=digest(reference),
             fit_sha256=fit_hash, reference_sha256=digest(mapped),
             training_rows=counts['train'], validation_rows=counts['valid']), freeze=True)


if __name__ == '__main__':
    main()
