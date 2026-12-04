"""Repeat the two registered S09 portfolio velocity-intervention protocols."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess
import sys

from run_s19_guidance_history import digest, read, save
from run_s19_s09_feedback_teacher import HISTORY, OUTPUT, ROOT, run_stage


PROTOCOLS = {'D53_teacher_neighborhood': 40, 'D54_teacher_released_neighborhood': 80}
PROBE = ROOT/'scripts/probe_s09_teacher_neighborhood.py'
ANALYZER = ROOT/'scripts/analyze_s09_teacher_neighborhood.py'
IMPULSES = [['none', [0., 0., 0.]], ['x_pos', [.02, 0., 0.]], ['x_neg', [-.02, 0., 0.]],
            ['y_pos', [0., .02, 0.]], ['y_neg', [0., -.02, 0.]], ['z_pos', [0., 0., .02]], ['z_neg', [0., 0., -.02]]]


def verify(folder, collector, candidate, seeds, step, report):
    protocol = read(folder/'protocol.json')
    summary = read(folder/'summary.json')
    if ((protocol['prefix_steps'], protocol.get('intervention_step', 40), protocol['suffix_steps']) != (40, step, 800-step)
            or protocol['impulses'] != IMPULSES or protocol['impulse_unit'] != 'm/s' or protocol['seeds'] != seeds
            or protocol['collection_sha256'] != digest(collector/'results.json')
            or protocol['teacher_checkpoint_sha256'] != digest(candidate/'params.pkl')
            or protocol['additional_policy_updates'] or summary['policy_updates']):
        raise ValueError(f'The causal disturbance protocol or its sources differ at {folder}')
    subprocess.run([sys.executable, ANALYZER, '--input', folder, '--output', report], cwd=ROOT, check=True)
    evidence = read(report/'evidence.json')
    if (evidence['status'] != 'verified_training_diagnostic'
            or evidence['summary_sha256'] != digest(folder/'summary.json')):
        raise ValueError(f'The neighborhood results are unverified at {folder}')
    rows = read(folder/'results.json')
    performance = {seed: dict(feedback=sum(row['success30'] for row in rows if row['seed'] == seed and not row['replay']),
                              replay=sum(row['success30'] for row in rows if row['seed'] == seed and row['replay']),
                              allocated_directions=len(IMPULSES), reached_intervention=seed in evidence['reached_intervention'])
                   for seed in seeds}
    return dict(intervention_step=step, by_training_seed=performance, verified=evidence,
                simulated_suffix_controls=summary['control_steps'], warmup_controls=summary.get('learned_warmup_control_steps', 0))


def replay(output, collector, candidate, seeds):
    output.mkdir(parents=True, exist_ok=True)
    studies = {}
    for job, step in PROTOCOLS.items():
        if not seeds:
            continue
        folder = output/job
        run_stage(folder, PROBE, '--collector', collector, '--portfolio', candidate,
                  '--intervention-step', step, '--record-early-failure')
        studies[job] = verify(folder, collector, candidate, seeds, step, folder/'report')
    save(output/'data_binding.json', dict(training_seeds=seeds, studies=studies, additional_policy_updates=0,
         source_checkpoint_sha256=digest(candidate/'params.pkl'),
         verified_teacher_binding_sha256=digest(collector/'data_binding.json')))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true', required=True)
    parser.parse_args()
    collector = HISTORY/'D44_teacher_full_pool'
    candidate = HISTORY/'confirmation_portfolio_20261019/candidate'
    report = OUTPUT/'archived_neighborhood'
    checked = {job: verify(HISTORY/job, collector, candidate, [90531, 90540], step, report/job)
               for job, step in PROTOCOLS.items()}
    save(report/'verification.json', checked)


if __name__ == '__main__':
    main()
