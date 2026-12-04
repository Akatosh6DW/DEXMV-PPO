"""Attribute forbidden contact in S12 by replaying the saved native physics inputs."""

from argparse import ArgumentParser
from pathlib import Path

import mujoco
import numpy as np

from diagnose_s19_s12_contact_previews import check_preview
from run_s19_s12 import ARCHIVE, OUTPUT, PANEL_BATCH, STEPS, TRAINED, check_panel, digest, frozen, read, write
from s12_physics_worker import SoftWorker
from s12_soft import SoftConfig


def forbidden_contacts(sim):
    model, data = sim.model, sim.data
    evidence = []
    wrench = np.empty(6, dtype=float)
    for index, contact in enumerate(data.contact[:data.ncon]):
        if sim.flex not in contact.flex or contact.dist > 0:
            continue
        side = 0 if contact.flex[0] == sim.flex else 1
        geom = int(contact.geom[1-side])
        if geom < 0 or geom == sim.tray_geom or sim.geom_palm[geom]:
            continue
        mujoco.mj_contactForce(model, data, index, wrench)
        force = float(wrench[0])
        if force <= 0:
            continue
        inward = None
        if sim.geom_finger[geom] >= 0:
            normal = contact.frame[:3] * (1 if side == 1 else -1)
            inward = float(-(normal @ data.xmat[model.geom_bodyid[geom]].reshape(3, 3))[0])
            if force <= .02 or (sim.geom_pad[geom] and inward >= .4):
                continue
            reason = 'normal_outside_pad' if sim.geom_pad[geom] else 'nonpad_finger_surface'
        else:
            reason = 'non_hand_geometry'
        evidence.append(dict(geom=model.geom(geom).name, body=model.body(model.geom_bodyid[geom]).name,
                             point_world_m=contact.pos.copy().tolist(), inward_normal_component=inward,
                             force_n=force, reason=reason))
    return evidence


def replay_to_violation(config, trace, expected_model):
    worker = SoftWorker(SoftConfig(**config))
    if worker.sim.xml != expected_model:
        raise ValueError('Reconstructed S12 model differs from evaluated model')
    released = trace['time'] >= config['release_sec']+.5
    first, = np.flatnonzero(released & (trace['forbidden_force_n'] >= .02))[:1]
    offset = trace['offset'][0]
    packed = worker.single('s12_reset', offset)
    original_audit = worker.sim.audit
    peak = None

    def observe_substep(*args, **kwargs):
        nonlocal peak
        row = original_audit(*args, **kwargs)
        total = row['forbidden_force_n']
        if total >= .02 and (peak is None or total > peak['forbidden_force_n']):
            contacts = forbidden_contacts(worker.sim)
            if not np.isclose(sum(entry['force_n'] for entry in contacts), total, atol=1e-12, rtol=0.):
                raise ValueError('Forbidden contact attribution differs from the physics audit')
            peak = dict(time_sec=row['time'], forbidden_force_n=total, contacts=contacts)
        return row

    fields = dict(qpos='qpos', qvel='qvel', ctrl='ctrl', mocap='mocap_pos', mocap_quat='mocap_quat',
                  vertices='vertices')
    for index in range(first+1):
        if index == first:
            worker.sim.audit = observe_substep
        packed = worker.single('s12_step', packed['integration_words'], trace['desired_ctrl'][index], offset)
        for saved, native in fields.items():
            np.testing.assert_array_equal(packed[native], trace[saved][index], err_msg=f'{saved} at step {index}')
        np.testing.assert_equal(float(packed['audit'][8]), trace['forbidden_force_n'][index])
    if peak is None or np.float32(peak['forbidden_force_n']) != trace['forbidden_force_n'][first]:
        raise ValueError('No matching forbidden force on the first affected control frame')
    return dict(first_affected_frame_sec=float(trace['time'][first]), replayed_control_intervals=int(first+1),
                archived_force_n=float(trace['forbidden_force_n'][first]), peak_substep=peak)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--arm', choices=TRAINED, required=True)
    parser.add_argument('--step', type=int, choices=STEPS, required=True)
    args = parser.parse_args()
    study, _, anchors = frozen()
    if args.seed not in study['train_seeds']:
        parser.error('Training seed must come from the frozen S12 protocol')
    label = f'{args.arm}_s{args.seed}'
    run = OUTPUT/'training'/label
    checkpoint = f'step_{args.step:09d}'
    weight = digest(run/checkpoint/'params.pkl')
    seeds = study['conditions']['nominal']['seeds']
    cases = {}
    for index in range(0, len(seeds), PANEL_BATCH):
        batch = seeds[index:index+PANEL_BATCH]
        folder = OUTPUT/'heldout/nominal'/label/checkpoint/'batches'/f'seed_{batch[0]}'
        rows = check_panel(folder, run, 'nominal', batch, anchors['nominal'][index:index+len(batch)], weight)
        config = read(folder/'evaluation_config.json')['soft_config']
        preview = folder/f'trajectory_{batch[0]}.npz'
        with np.load(preview, allow_pickle=False) as trace:
            reference = check_preview(trace, rows[0], config)
            if reference['post_release_forbidden_first_sec'] is None:
                continue
            result = replay_to_violation(config, trace, (folder/'model.xml').read_text())
        cases[batch[0]] = dict(trace_sha256=digest(preview), **result)
        geoms = [row['geom'] for row in result['peak_substep']['contacts']]
        print(batch[0], result['replayed_control_intervals'], geoms, flush=True)
    write(args.output, dict(protocol_sha256=digest(ARCHIVE/'protocol.json'), checkpoint_sha256=weight,
                            arm=label, online_steps=args.step, scope='Nominal batch previews with post-release violations',
                            verified_state_fields=['qpos', 'qvel', 'ctrl', 'mocap', 'mocap_quat', 'vertices',
                                                   'forbidden_force_n'], cases=cases))


if __name__ == '__main__':
    main()
