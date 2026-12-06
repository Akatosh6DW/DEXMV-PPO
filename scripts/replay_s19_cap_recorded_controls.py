"""Replay archived CAP actuator controls through the checksum-matched compiled MuJoCo models."""
from argparse import ArgumentParser
from pathlib import Path

import mujoco
import numpy as np

from oakink_cap_native import CapNativePhysics
from run_s19_guidance_history import digest, read, save
from s19_fixed_cap_scout import ROOT

CAP = ROOT/'artifacts/orca_benchmark_suite/S19/CAP_F01'
EARLY = CAP/'early_development/evaluation_smokes'
JOB = 'CAP31_auditable_residual_smoke'
FIELDS = ('qpos','qvel','ctrl','cap_center','finger_force','cap_fingers','floor_contact','bottle_contact',
          'hand_penetration','thread_active')


def playback(folder, initial, release, binary, trace_sha):
    report = read(folder/'report.json')
    trace = folder/'trajectories.npz'
    model_path = folder/'model.mjb'
    if (digest(trace) != trace_sha or report['trace_sha256'] != trace_sha or
            digest(model_path) != binary or report['model_sha256'] != binary):
        raise ValueError(f'Compiled CAP model or trace differs at {folder}')
    for module in ('oakink_cap_native.py','oakink_cap_dynamics.py'):
        if digest(ROOT/'scripts'/module) != report['sources'][module]:
            raise ValueError(f'Archived CAP simulation source differs: {module}')
    model = mujoco.MjModel.from_binary_path(str(model_path))
    substeps = round(.05/model.opt.timestep)
    if abs(substeps*model.opt.timestep-.05) > 1e-12:
        raise ValueError('Native CAP control period differs')
    physics = CapNativePhysics(model,release,substeps)
    with np.load(trace,allow_pickle=False) as archive:
        data = {k:archive[k] for k in (*FIELDS,'reset_qpos','active','alive')}
    cases,frames = data['active'].shape
    if frames != 400 or not 0 < cases <= len(report['seeds']):
        raise ValueError(f'Invalid trace dimensions at {folder}')
    for case in range(cases):
        state = physics._single('reset', data['reset_qpos'][case,0], initial)
        np.testing.assert_array_equal(state.qpos,data['reset_qpos'][case,0])
        for frame,control in enumerate(data['ctrl'][case]):
            state = physics._single('step',state.integration_words,control)
            for key in FIELDS:
                if not np.array_equal(getattr(state,key),data[key][case,frame]):
                    raise ValueError(f'CAP trajectory differs at {folder} case {case}, frame {frame}, {key}')
    return dict(seeds=report['seeds'][:cases],frames_per_case=frames,substeps_per_frame=substeps,
                active_frames=int(data['active'].sum()),trace_sha256=trace_sha,model_sha256=binary)


def audit():
    validation = EARLY/'cap31_release_audit.json'
    if digest(validation) != '6d260825245901dd240574ecc312227e65773634119fa3f95da33ff7f95e4d5e':
        raise ValueError('CAP release-angle or scenario evidence changed')
    frozen = read(validation)
    source = EARLY/'original'/JOB/'nominal/initial'
    report = read(source/'report.json')
    if (report['baseline'] != 'initial' or report['model_source_sha256'] != frozen['model_source_sha256']
            or digest(source/'trajectories.npz') != report['trace_sha256']):
        raise ValueError('Archived constant-control baseline differs')
    with np.load(source/'trajectories.npz',allow_pickle=False) as z:
        controls = z['desired_ctrl']
        initial = controls[0,0].copy()
        np.testing.assert_array_equal(controls,np.broadcast_to(initial,controls.shape))
    release = np.deg2rad(frozen['release_angle_degrees'])
    results = {}
    for name, item in frozen['cases'].items():
        for arm in ('original','recovery'):
            folder = EARLY/arm/JOB/name/'policy'
            results[str(folder.relative_to(CAP))] = playback(folder,initial,release,item['binary_model_sha256'],
                                                            item['paired'][arm]['trace_sha256'])
    for step in (0,81920):
        folder = CAP/'heldout/recovery_R1_s401/nominal'/f'step_{step:09d}'
        row = read(folder/'report.json')
        if row['model_source_sha256'] != frozen['model_source_sha256'] or row['scenario'] != 'nominal':
            raise ValueError('Formal CAP nominal condition differs')
        results[str(folder.relative_to(CAP))] = playback(folder,initial,release,
            frozen['cases']['nominal']['binary_model_sha256'],row['trace_sha256'])
    return dict(fields=FIELDS,release_evidence_sha256=digest(validation),initial_control_trace_sha256=report['trace_sha256'],
                compared_cases=sum(len(row['seeds']) for row in results.values()),
                compared_frames=sum(len(row['seeds'])*row['frames_per_case'] for row in results.values()),results=results)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    result = audit()
    save(args.output,result,freeze=True)
    print(result['compared_cases'],'trajectories;',result['compared_frames'],'control frames exactly matched',flush=True)
