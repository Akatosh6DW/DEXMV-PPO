"""Reconstruct released S05/S06 scene and motion bytes using the original transforms."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from run_s19_pad_physics import ROOT, SUITE, digest, packet, read, save


PLANS = {
    'S05': {'early_reference_replay': 'b635cf56354dafc3897e2c8dd90d373fcc2f6c8ef3931c29ccde191bb961ef0b',
            'solver_reference_replay': 'f2756eaada3d45086ceda8fca3f287184fab2968749d6e8774ae590becc468b2'},
    'S06': {'early_reference_replay': '4fe98affbf47bba5c88eb7fd7f2e226205a834b43c7d4df220c5328e8787c93f',
            'solver_reference_replay': '5a7d20f094517da2e27b2c2a964a00f6893490a3fce7b697c0019dffa707e53f'},
}


def published(task, phase):
    path = SUITE/'S19'/task/phase/'protocol.json'
    if digest(path) != PLANS[task][phase]:
        raise ValueError(f'Published protocol differs at {path}')
    return read(path)


def archive(packet_data):
    stream = BytesIO()
    np.savez_compressed(stream, **packet_data)
    return stream.getvalue()


def xml_bytes(tree):
    return ET.tostring(tree.getroot(), encoding='unicode').encode('utf-8')


def solver_source(task, name, base):
    tree = ET.parse(base)
    option = tree.find('option')
    if task == 'S05':
        group, label = name.split('/')
        parameter, value = label.split('_')
        if parameter == 'noslip':
            option.set('noslip_iterations', value)
        else:
            # P19 used the integer defaults; P20 used the float command-line values.
            option.set('impratio', str(float(value)) if group.startswith('P20_') else value)
    elif name != 'P03_refine':
        option.set('impratio', '2.2' if name == 'P05_probe' else '4.0')
        if name == 'P08_probe':
            option.set('timestep', '0.0025')
            for geom in tree.getroot().iter('geom'):
                geom.set('solref', '0.01 1')
        if name in ('P09_probe', 'V01_no_hand_contact'):
            option.set('integrator', 'implicit')
    return xml_bytes(tree)


def interpolate(target, times, controls):
    return np.stack([np.interp(target, times, column) for column in controls.T], axis=1)


def mounted_model(base, motion):
    tree = ET.parse(base)
    mount = tree.find(".//body[@name='right_mount']")
    rotation, shift = motion['mount_world_transform'], motion['mount_world_translation']
    position = np.fromstring(mount.get('pos'), sep=' ')
    quat = np.fromstring(mount.get('quat'), sep=' ')
    rotated = rotation @ Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
    mount.set('pos', ' '.join(map(str, rotation @ position + shift)))
    mount.set('quat', ' '.join(map(str, Rotation.from_matrix(rotated).as_quat()[[3, 0, 1, 2]])))
    position = motion['object_position']
    for body, target in (('cube', position), ('cube_support', position - [0, 0, .0305])):
        tree.find(f".//body[@name='{body}']").set('pos', ' '.join(map(str, target)))
    tree.find(".//body[@name='cube']").set('quat', ' '.join(map(str, motion['object_quaternion'])))
    return xml_bytes(tree)


def cube_motion(motion, duration, bounds, refined=False):
    times = np.arange(round(duration/.05) + 1)*.05
    mounted = 'mount_world_transform' in motion
    span = 3. if mounted else duration
    grid = np.arange(round(span/.05) + 1)*.05
    source_time = motion['source_time']
    ctrl = interpolate(grid/span, source_time/source_time[-1], motion['raw_ik_ctrl'])
    if mounted:
        ctrl = interpolate(times/duration, grid/grid[-1], ctrl)
    if refined:
        ctrl[:, motion['refinement_actuators']] += np.minimum(times, 1.)[:, None]*motion['refinement_delta']
        return archive(dict(motion, ctrl=np.clip(ctrl, *bounds), time=times))
    base = {key: value for key, value in motion.items() if key not in ('refinement_actuators', 'refinement_delta')}
    return archive(dict(base, ctrl=ctrl, time=times))


def before_mount(motions, expected):
    first, second = motions
    transform = 'mount_world_transform'
    rotation = first[transform].T @ first['object_to_world_rotation']
    np.testing.assert_array_equal(rotation, second[transform].T @ second['object_to_world_rotation'])
    for key in ('raw_ik_ctrl', 'source_time', 'source_local_tips', 'initial_ctrl'):
        np.testing.assert_array_equal(first[key], second[key])
    data = {key: value for key, value in first.items() if not key.startswith(('mount_', 'refinement_'))}
    t = np.arange(61)*.05
    data.update(ctrl=interpolate(t/3., data['source_time']/data['source_time'][-1], data['raw_ik_ctrl']),
                time=t, object_to_world_rotation=rotation, object_quaternion=Rotation.from_matrix(rotation).as_quat()[[3,0,1,2]])
    # Reversing the stored translation rounds the three position coordinates. Filter the
    # neighboring floats through both original forward transforms, then check the published bytes.
    xyz = np.linalg.solve(first[transform], first['object_position']-first['mount_world_translation'])
    choices = []
    for coordinate in xyz:
        nearby = {coordinate}
        for direction in (-np.inf, np.inf):
            candidate = coordinate
            for _ in range(8):
                candidate = np.nextafter(candidate, direction)
                nearby.add(candidate)
        choices.append(sorted(nearby))
    for candidate in product(*choices):
        position = np.array(candidate)
        if all(np.array_equal(m['object_position']-m[transform]@position, m['mount_world_translation']) for m in motions):
            raw = archive(dict(data, object_position=position))
            if sha256(raw).hexdigest() == expected:
                return raw
    raise ValueError('The recovered pre-mount motion does not match the published hash')


def early_sources(task, plan, base):
    if task == 'S06':
        aligned = Path(plan['cases']['P02_probe']['source'])
        motion = packet(aligned)
        original = SUITE.parent/'orca_cylinder_s02/source/selection96/selected_segment.npz'
        if digest(original) != '7740e6f15e5b81ecadcb487d6b53c1ff075380df7f06f4cf27f27f95a3f7b8d9':
            raise ValueError('Original cylinder segment differs')
        t = packet(original)['time']
        times = motion['time']
        initial = np.r_[-.25, np.zeros(16)]
        ctrl = interpolate(times/1.5, t/t[-1], motion['raw_ik_ctrl'])
        yield 'P01_probe', 'source', archive(dict(motion, ctrl=initial+(times/1.5)[:, None]*(ctrl-initial),
                                                  initial_ctrl=initial)), [aligned, original]
        start = motion['initial_ctrl']
        yield 'P04_probe', 'source', archive(dict(motion, ctrl=start+(times/times[-1])[:, None]*(
            motion['ctrl'][-1]-start))), [aligned]
        return
    bounds = mujoco.MjModel.from_xml_path(str(base)).actuator_ctrlrange.T.copy()
    folders = SUITE/'S19/S05/development_history/mapping'
    source_groups = {
        'P17_original_mount_refinement': [('P16_nonpad_clearance', 1.5, False)],
        'P12_refinement_bound40': [('P10_negative_y_mount', 1.5, False), ('P12_refinement_bound40', 1.5, True)],
        'P09_long_refinement': [('P05_mount_alignment', 3., False), ('P06_close_before_release', 1.5, False),
                                ('P09_long_refinement', 1.5, True)]}
    mounted_inputs = []
    for representative, cases in source_groups.items():
        item = plan['cases'][representative]
        # P17 was mapped at the P19 solver setting. The original P17 reference also survives.
        if representative == 'P17_original_mount_refinement':
            file = Path(item['source'])
        else:
            key = sha256(f"{item['model_sha256']}:{item['source_sha256']}".encode()).hexdigest()
            file = folders/key/'fit/original_reference.npz'
            fit = read(file.with_name('fit.json'))
            if (fit['source_sha256'] != item['source_sha256'] or fit['model_sha256'] != item['model_sha256']
                    or digest(file) != fit['methods']['original']['ref_sha256']):
                raise ValueError(f'Original reference bank changed at {file}')
        motion = packet(file)
        if 'mount_world_transform' in motion:
            mounted_inputs.append((file, motion))
            model_bytes = mounted_model(base, motion)
            for name, row in plan['cases'].items():
                if row['model_sha256'] == item['model_sha256']:
                    yield name, 'model', model_bytes, [base, file]
        for name, duration, refined in cases:
            yield name, 'source', cube_motion(motion, duration, bounds, refined), [base, file]
    files, motions = zip(*mounted_inputs, strict=True)
    target = 'P02_full_rotation'
    yield target, 'source', before_mount(motions, plan['cases'][target]['source_sha256']), list(files)


def restore(task, write):
    early = published(task, 'early_reference_replay')
    solver = published(task, 'solver_reference_replay')
    fit_file = SUITE/'S19'/task/'map_R1/fit.json'
    if digest(fit_file) != solver['fit_sha256']:
        raise ValueError('Solver fit differs from the frozen plan')
    origin = 'P17_original_mount_refinement' if task == 'S05' else 'P02_aligned_wrist'
    base = SUITE/task/origin/'model.xml'
    reference = SUITE/task/('P17_original_mount_refinement' if task == 'S05' else 'P09_implicit')/'reference.npz'
    source_sha = read(fit_file)['source_sha256']
    receipt = {}
    def bind(path, raw, expected, inputs):
        path = Path(path)
        if not path.is_relative_to(SUITE/task):
            raise ValueError(f'Invalid archive path {path}')
        actual = sha256(raw).hexdigest()
        if actual != expected or (path.exists() and digest(path) != expected):
            raise ValueError(f'Cannot bind {path} to its published SHA-256')
        if write and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(raw)
            if digest(path) != expected:
                raise IOError(f'Incomplete restore at {path}')
        receipt[str(path.relative_to(ROOT))] = dict(sha256=expected, inputs={
            str(file.relative_to(ROOT)): digest(file) for file in inputs})
    for name, item in solver['cases'].items():
        bind(item['model'], solver_source(task, name, base), item['model_sha256'], [base])
        bind(item['source'], reference.read_bytes(), source_sha, [reference])
    for name, field, raw, inputs in early_sources(task, early, base):
        item = early['cases'][name]
        bind(item[field], raw, item[field+'_sha256'], inputs)
    return receipt


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Create missing files only after exact byte verification')
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args()
    evidence = {task: restore(task, args.write) for task in PLANS}
    if args.receipt:
        save(args.receipt, evidence, freeze=True)
    print('Verified source paths:', {task: len(rows) for task, rows in evidence.items()})
