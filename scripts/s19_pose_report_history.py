"""Keep a published pose report and verify the newer threshold fields in a sidecar."""
import json

from run_s19_pose_matrix import digest, freeze, load


def freeze_pose_report_sidecar(published, report, expected_sha256):
    if digest(published) != expected_sha256:
        raise ValueError(f'Historical pose report changed: {published}')
    previous_schema = json.loads(json.dumps(report))
    curves = [model['curve'] for group in previous_schema['strata'].values() for model in group['curves'].values()]
    if 'fixed_direction_summary' in previous_schema:
        curves.extend(previous_schema['fixed_direction_summary']['curves'].values())
    for curve in curves:
        for field in ('first_threshold_step', 'sustained_onset_step', 'confirmation_step',
                      'first_step_sustained_to_end', 'confirmation_step_sustained_to_end'):
            curve.pop(field)
    if previous_schema != load(published):
        raise ValueError(f'Replayed outcomes differ from the published pose report: {published}')
    freeze(published.with_name(published.stem+'_handoff.json'),report)
