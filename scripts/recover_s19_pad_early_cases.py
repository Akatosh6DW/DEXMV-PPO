"""Run the documented early S05 recipes and restore only byte-exact verified references."""
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import sys
from tempfile import NamedTemporaryFile, mkdtemp

import numpy as np

from restore_s19_pad_sources import published
from run_s19_pad_physics import ROOT, SUITE, digest, packet, read, save, wait_for_memory


IK_CONTACT = 'pre-P16 uniform 0.8 mm'
IK = {
    'P01_pad_ik': ['--starts', '12'],
    'P02_full_rotation': ['--starts', '16', '--full-rotation'],
    'P03_source_x_up': ['--starts', '12', '--up-axis', 'x'],
    'P04_source_negative_y': ['--starts', '12', '--up-axis', 'negative-y'],
    'P13_free_wrist': ['--starts', '16', '--up-axis', 'negative-y', '--free-wrist', '--duration', '1.5'],
    'P14_free_wrist_workspace': ['--starts', '16', '--up-axis', 'negative-y', '--free-wrist', '--duration', '1.5',
                                 '--y-min=-.1'],
}
REFINED = {
    'P15_original_mount_baseline': ('P14_free_wrist_workspace', ['--baseline-only', '--probe-seconds', '40']),
    'P07_bounded_refinement': ('P06_close_before_release', ['--iterations', '6']),
    'P08_refinement_bound24': ('P06_close_before_release', ['--bound', '.24', '--iterations', '10']),
    'P11_source_up_refinement': ('P10_negative_y_mount', ['--bound', '.24', '--iterations', '12', '--probe-seconds', '40']),
}


def motion_source(plan):
    source = Path(plan['cases']['P17_original_mount_refinement']['source'])
    if digest(source) != plan['cases']['P17_original_mount_refinement']['source_sha256']:
        raise ValueError('The retained source reference differs')
    original = packet(source)
    # Three geometry fits retained identical input frames, independently of the output controller.
    for name in ('P09_long_refinement', 'P12_refinement_bound40'):
        row = plan['cases'][name]
        path = Path(row['source'])
        if digest(path) != row['source_sha256']:
            raise ValueError(f'The retained motion differs at {name}')
        other = packet(path)
        for key, shape in [('source_local_tips', (96, 2, 3)), ('source_time', (96,))]:
            if original[key].shape != shape or not np.isfinite(original[key]).all():
                raise ValueError(f'Invalid {key} at {name}')
            np.testing.assert_array_equal(original[key], other[key])
    return source


def bind(path, source, expected):
    if digest(source) != expected:
        raise ValueError(f'Regenerated SHA-256 differs: {source.name}')
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent) as temporary:
            temporary.write(source.read_bytes())
            temporary.flush()
            try:
                os.link(temporary.name, path)
            except FileExistsError:
                pass
    if digest(path) != expected:
        raise ValueError(f'Destination SHA-256 differs: {path}')


def regenerate(output, plan, name, original, minimum):
    item = plan['cases'][name]
    target = Path(item['source'])
    if target.is_file():
        if digest(target) != item['source_sha256']:
            raise ValueError(f'Existing reference differs at {name}')
        return dict(status='verified', reference_sha256=digest(target))
    options = IK.get(name)
    if options is None:
        parent, options = REFINED[name]
        prior = plan['cases'][parent]
        ref, scene = Path(prior['source']), Path(prior['model'])
        if not ref.is_file():
            return dict(status='missing_parent', parent=parent)
        if digest(ref) != prior['source_sha256'] or digest(scene) != prior['model_sha256']:
            raise ValueError(f'Source or scene differs at {parent}')
    wait_for_memory(minimum, f'S05/{name} original reconstruction')
    attempt = Path(mkdtemp(prefix=name+'-', dir=output))
    candidate = attempt/'candidate'
    if name in IK:
        command = [sys.executable, '-u', '-c',
                   'import sys; from pathlib import Path; from retarget_s05_pads import main; '
                   'main(motion_packet=Path(sys.argv.pop(1)), pre_p16_contact=True)', str(original)]
    else:
        input_dir = attempt/'input'
        input_dir.mkdir()
        (input_dir/'model.xml').symlink_to(scene)
        (input_dir/'reference.npz').symlink_to(ref)
        command = [sys.executable, '-u', str(ROOT/'scripts/refine_s05_reference.py'), '--input', str(input_dir)]
    command += ['--output', str(candidate), *options]
    with (attempt/'run.log').open('x') as log:
        launched = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    result = dict(attempt=attempt.name, recipe=options, exit=launched.returncode)
    if name in IK:
        result['ik_contact_objective'] = IK_CONTACT
    if launched.returncode:
        return dict(result, status='program_failed')
    ref = candidate/'reference.npz'
    observed, model_hash = digest(ref), digest(candidate/'model.xml')
    same = read(candidate/'report.json')['probes'] == item['archival_episodes']
    if observed != item['source_sha256'] or model_hash != item['model_sha256'] or not same:
        return dict(result, status='historical_mismatch', generated_reference_sha256=observed,
                    model_sha256=model_hash, exact_archival_episodes=same)
    bind(target, ref, item['source_sha256'])
    bind(Path(item['model']), candidate/'model.xml', item['model_sha256'])
    return dict(result, status='verified', reference_sha256=observed, model_sha256=model_hash,
                exact_archival_episodes=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-inputs', action='store_true')
    parser.add_argument('--minimum-memory-kib', type=int, default=6000000)
    args = parser.parse_args()
    if args.minimum_memory_kib < 1:
        parser.error('Positive memory threshold required')
    plan = published('S05','early_reference_replay')
    source = motion_source(plan)
    from retarget_s05_pads import MODEL
    for name in IK:
        if digest(MODEL) != plan['cases'][name]['model_sha256']:
            raise ValueError('Base hand scene changed')
    if args.check_inputs:
        print('Original 96 source frames equal in three bound references; all six IK cases use the registered scene.')
        sys.exit(0)
    args.output.mkdir(parents=True, exist_ok=True)
    progress = args.output/'progress.json'
    results = read(progress) if progress.exists() else {}
    for name in (*IK,*REFINED):
        previous = results.get(name, {})
        if previous.get('status') == 'verified':
            continue
        if previous.get('status') == 'historical_mismatch' and (
                name not in IK or previous.get('ik_contact_objective') == IK_CONTACT):
            continue
        results[name] = regenerate(args.output,plan,name,source,args.minimum_memory_kib)
        save(progress,results)
        print(name, results[name], flush=True)
    if any(record['status'] != 'verified' for record in results.values()):
        sys.exit(1)
