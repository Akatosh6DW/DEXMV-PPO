"""Compare the validated phase-strain reference against the two frozen S17 controls."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from probe_s17_ball import load_plan, replay
from report_s19_cube import paired
from run_s19_pose_matrix import freeze, load
from s17_ball import MAX_FORCE, MAX_PENETRATION, MAX_STRAIN
from s17_formal_control import MATERIAL, grade
from s17_formal_replay import condition_args, load_layers, native_policy
from s19_handoff_provenance import freeze_sources
from s19_ball_worker import make_sim
from screen_s19_soft_phase_strain import MAPPINGS, OUT, PLAN, SOURCE, SUITE, digest, phase_peaks


ARCHIVE = SUITE/'S19/ball/S17_repeats/soft'
CASES = list(range(2744000,2744064))
REPEATS = (0,1,2)


def train_or_verify(repeat, chosen):
    outputs = {}
    for arm in ('original','recovery','constrained'):
        previous = None
        for phase in range(3):
            source = ARCHIVE / f'original_matched_s{repeat}_p{phase}'
            template = load(source/'config.json')
            run = (OUT/'train'/f'constrained_s{repeat}_p{phase}' if arm=='constrained'
                   else ARCHIVE/f'{arm}_matched_s{repeat}_p{phase}')
            if arm=='constrained' and not (run/'summary.json').is_file():
                run.parent.mkdir(parents=True,exist_ok=True)
                command = [sys.executable,'-u',str(Path(__file__).with_name('train_s19_ball.py')),
                           '--candidate',str(chosen),'--output',str(run)]
                for key in ('material','method','seed','steps','course','interval','workers','eval_workers','dev_count','num_envs'):
                    command.extend(('--'+key.replace('_','-'),str(template[key])))
                if previous:
                    command.extend(('--init',str(previous)))
                if (run/'s19_resume.json').exists():
                    command.append('--resume')
                with run.with_name(run.name+'.log').open('a') as stream:
                    subprocess.run(command,check=True,stdout=stream,stderr=subprocess.STDOUT)
            cfg = load(run/'config.json')
            mapping = load(run/'s19_mapping.json')
            expected_candidate = chosen if arm=='constrained' else load(SOURCE)['methods'][arm]['by_context']['soft_s17']
            expected_mapping = list(MAPPINGS[expected_candidate])
            if (any(cfg[k]!=template[k] for k in ('material','method','seed','course','steps','interval','num_envs','dev_count'))
                    or cfg['parent'] is not None or cfg['incremental'] or cfg['course']!=1.
                    or mapping['mapping']!=expected_mapping or digest(source/'model.xml')!=digest(run/'model.xml')
                    or load(run/'summary.json')['status']!='completed'):
                raise ValueError(f'Wrong direct-training stage: {run}')
            if previous is not None:
                if Path(cfg['init']).resolve()!=previous.resolve() or mapping['init_sha256']!=digest(previous):
                    raise ValueError(f'Wrong initial weights for stage: {run}')
            elif cfg['init'] is not None:
                raise ValueError('Unexpected initial checkpoint in phase zero')
            if phase==0:
                outputs[arm,0] = (run/'step_000000000/params.pkl',expected_mapping)
            previous = run/'step_000020480/params.pkl'
        outputs[arm,61440] = (previous,expected_mapping)
    return outputs


def formal_panel(repeat, arm, step, weight, mapping):
    folder = OUT/'heldout'/f's{repeat}'/arm/f'step_{step:09d}'
    freeze(folder/'binding.json',dict(weight_sha256=digest(weight),mapping=mapping,
           seeds=CASES,plan_sha256=digest(PLAN),material='soft',condition='nominal'))
    sim = make_sim(load_plan(PLAN),condition_args('soft','nominal'),mapping)
    layers = load_layers(weight)
    rows = []
    for seed in CASES:
        path = folder/f'{seed}.json'
        if not path.is_file():
            native,_ = native_policy('residual',layers)
            reset = {}
            def target(current):
                if not reset:
                    for field in ('qpos','qvel'):
                        reset[field] = sha256(getattr(current.data,field).tobytes()).hexdigest()
                return native(current)
            def score(samples):
                return dict(grade(samples,()), strain_by_phase=phase_peaks(samples),
                            peak_forbidden_force_n=max(row['forbidden_force_n'] for row in samples))
            episode,_ = replay(sim,seed,jitter=.002,preload=MATERIAL['soft']['preload'],course=1.,
                               policy=target,grader=score)
            serial = json.loads(json.dumps(episode,default=lambda value:value.tolist(),allow_nan=False))
            freeze(path,dict(serial,initial_state=reset))
        row = load(path)
        if row['seed']!=seed or row['delivery']!=(row['strict_hold'] and row['full_quality']):
            raise ValueError(f'Wrong seed or physical grading: {path}')
        rows.append(row)
    return rows


def physical_failures(rows):
    counts = dict(force=0, penetration=0, strain=0, forbidden_contact=0, low_volume=0)
    phases = {name: dict(exceeded=0, incomplete=0) for name in ('approach', 'closure', 'withdrawal')}
    for row in rows:
        failures = dict(force=row['peak_force_n'] > MAX_FORCE,
                        penetration=row['peak_penetration_m'] > MAX_PENETRATION,
                        strain=row['peak_strain'] > MAX_STRAIN,
                        forbidden_contact=row['peak_forbidden_force_n'] >= .02,
                        low_volume=row['min_volume_ratio'] <= .05)
        if bool(row['full_quality']) != (not any(failures.values())):
            raise ValueError(f'Physical records disagree with the S17 quality label for seed {row["seed"]}')
        for name, failed in failures.items():
            counts[name] += int(failed)
        for name, phase in row['strain_by_phase'].items():
            phases[name]['exceeded'] += int(phase['peak'] is not None and phase['peak'] > MAX_STRAIN)
            phases[name]['incomplete'] += int(not phase['complete'])
    return dict(whole_episode=counts, presupport_strain=phases)


def main():
    freeze_sources(OUT, ('screen_s19_soft_phase_strain.py', 'run_s19_soft_phase_strain.py',
                         'train_s19_ball.py', 'probe_s17_ball.py', 's17_ball.py', 's17_formal_control.py',
                         's17_formal_replay.py', 's19_ball_worker.py', 's19_ball_timing.py',
                         's19_ball_recovery_labels.py', 's18_physics.py', 'report_s19_cube.py'))
    decision = load(OUT/'selection.json')
    if not decision['qualified_for_training']:
        freeze(OUT/'report.json',dict(qualified_for_training=False,chosen=decision['chosen'],
               selection_sha256=digest(OUT/'selection.json'),new_online_steps=0))
        return
    results = {}
    initial = None
    for repeat in REPEATS:
        runs = train_or_verify(repeat,decision['chosen'])
        summary = {}
        for step in (0,61440):
            by_arm = {}
            counts = {}
            for arm in ('original','recovery','constrained'):
                rows = formal_panel(repeat,arm,step,*runs[arm,step])
                resets = [row['initial_state'] for row in rows]
                if initial is not None and resets!=initial:
                    raise ValueError('Policies were evaluated on different soft-ball resets')
                initial = resets
                by_arm[arm] = {row['seed']:int(row['delivery']) for row in rows}
                counts[arm] = dict(cases=len(rows),strict_delivery=sum(by_arm[arm].values()),
                    hold_short=sum(not row['strict_hold'] for row in rows),
                    failed_physical_quality=sum(not row['full_quality'] for row in rows),
                    invalid_physics=sum(not row['numerical_ok'] for row in rows),
                    max_strain=max(row['peak_strain'] for row in rows),
                    physical_failures=physical_failures(rows))
            summary[step] = dict(arms=counts,constrained_vs_r1=paired(by_arm['constrained'],by_arm['recovery']),
                                 constrained_vs_original=paired(by_arm['constrained'],by_arm['original']))
        results[repeat] = summary
    freeze(OUT/'report.json',dict(qualified_for_training=True,selection_sha256=digest(OUT/'selection.json'),
           chosen=decision['chosen'],test_seeds=CASES,training_repeats=REPEATS,results=results))


if __name__=='__main__':
    main()
