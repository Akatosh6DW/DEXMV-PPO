"""Check whether the S19 selector ablations actually change the policy inputs."""

from argparse import ArgumentParser
from pathlib import Path

from run_s19_guidance_history import digest, read, save


def selection(folder, name, arm, fit):
    if 'mapping' in arm:
        return dict(material_parameters=arm['mapping'])
    if 'scale' in arm and 'scales' in fit.get('protocol', {}):
        protocol = read(folder/'protocol.json')
        candidate = arm['candidate']
        if (protocol != fit['protocol'] or not 0 <= candidate < len(protocol['scales'])
                or protocol['scales'][candidate] != arm['scale']):
            raise ValueError(f'Mobile cap selection differs from its frozen parameters: {folder}')
        return dict(candidate=candidate, grip_correction_scale=arm['scale'])
    reference = folder / f'{name}_reference.npz'
    if not reference.is_file():
        environment = read(folder / f'{name}_env.json')
        reference = Path(environment['residual_prior']['dataset_path'])
    expected = arm.get('ref_sha256') or arm.get('reference_sha256') or arm['sha256']
    if digest(reference) != expected:
        raise ValueError(f'Ablation reference differs from its frozen fit: {reference}')
    return dict(reference_sha256=expected, candidates=arm.get('candidate_ids', arm.get('candidate')))


def conditional_references(folder, fit, methods):
    routes = {name: arm['by_condition'] for name, arm in methods.items() if 'by_condition' in arm}
    if not routes:
        return {}
    if set(routes) != methods.keys() or any(values.keys() != routes['recovery'].keys() for values in routes.values()):
        raise ValueError(f'Inconsistent condition-specific reference tables: {folder}')
    bank = {}
    exports = fit.get('candidates_sha256')
    for candidate in {candidate for table in routes.values() for candidate in table.values()}:
        bank[candidate] = dict(candidate=candidate)
        if exports is not None:
            path = folder/f'candidate_{candidate}_reference.npz'
            expected = exports[str(candidate)]
            if digest(path) != expected:
                raise ValueError(f'Condition-specific reference differs from its frozen fit: {path}')
            bank[candidate]['reference_sha256'] = expected
    return {condition: {name: bank[table[condition]] for name, table in routes.items()}
            for condition in routes['recovery']}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.root.rglob('fit.json')):
        fit = read(path)
        methods = fit.get('methods') or fit.get('modes', {})
        if not {'nominal', 'recovery'} <= methods.keys():
            continue
        values = {name: selection(path.parent, name, arm, fit) for name, arm in methods.items()}
        recovery = values['recovery']
        matches = [name for name in ('original', 'fixed', 'nominal') if values.get(name) == recovery]
        by_condition = conditional_references(path.parent, fit, methods)
        rows.append(dict(fit=str(path.relative_to(args.root)), fit_sha256=digest(path),
                         same_selection_as_recovery=matches, policies=values,
                         condition_specific_policies=by_condition,
                         conditional_exports_verified=bool(by_condition and 'candidates_sha256' in fit),
                         conditions_with_different_nominal_candidate=[
                             condition for condition, arms in by_condition.items()
                             if arms['nominal']['candidate'] != arms['recovery']['candidate']]))
    if not rows:
        raise ValueError('No frozen S19 mappings found')
    save(args.output, dict(fits=rows, nominal_matches=sum('nominal' in row['same_selection_as_recovery']
                                                         for row in rows),
                           fit_artifact_count=len(rows)))
    print('Matching nominal selections:', sum('nominal' in row['same_selection_as_recovery'] for row in rows),
          '/', len(rows))
    print('Different nominal selections:', [row['fit'] for row in rows
                                            if 'nominal' not in row['same_selection_as_recovery']])


if __name__ == '__main__':
    main()
