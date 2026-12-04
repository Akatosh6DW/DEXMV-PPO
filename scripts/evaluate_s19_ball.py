"""Evaluate S19 ball checkpoints under the original S17 scoring and perturbations."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from pickle import UnpicklingError

import numpy as np

from run_s19_ball_matrix import lock_output
from s12_physics_pool import PhysicsPool
from s17_formal_control import HELDOUT
from s17_formal_replay import evaluate, load_layers as load_runtime_layers
from s19_native_checkpoint import load_host_actor
from train_s17_formal import PLAN


WORKER = Path(__file__).with_name('s19_ball_worker.py')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_layers(path):
    if path is None:
        return None
    try:
        actor = load_host_actor(path)['params']
    except UnpicklingError:
        return load_runtime_layers(path)
    if set(actor) != {'hidden_0', 'hidden_1', 'hidden_2'}:
        raise ValueError('Unexpected registered actor architecture')
    return tuple(tuple(np.asarray(actor[f'hidden_{i}'][key], np.float32) for key in ('kernel', 'bias'))
                 for i in range(3))


def reference_replay_sources():
    return {name: digest(WORKER.with_name(name)) for name in (
        's19_ball_worker.py', 's17_formal_replay.py', 's17_ball.py', 's17_formal_control.py',
        's19_ball_timing.py', 'probe_s17_ball.py')}


def replay_binding(cfg, mapping, checkpoint_sha256, condition, seeds):
    """Bind the native plain-residual rollout, independently of the training phase."""
    return dict(checkpoint_sha256=checkpoint_sha256, seeds=list(seeds), condition=condition,
                material=cfg['material'], mapping=mapping['mapping'], plan_sha256=mapping['source_sha256'],
                method=cfg['method'], incremental=cfg.get('incremental', False),
                parent_sha256=mapping.get('parent_sha256'), course=1.,
                numpy=np.__version__, scipy=version('scipy'), mujoco=version('mujoco'),
                replay_sources=reference_replay_sources() | {
                    name: digest(WORKER.with_name(name)) for name in (
                        's12_physics_pool.py', 's12_physics_worker.py', 's19_native_checkpoint.py',
                        Path(__file__).name)})


def write_panel_files(directory, payloads):
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in payloads.items():
        path = directory/f'{name}.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_bytes(data)
        temporary.replace(path)


def reuse_phase_boundary(args, cfg, mapping, binding, directory):
    """Use a certified previous endpoint when the new phase starts at that same policy."""
    if not cfg.get('init') or cfg.get('parent') or cfg.get('incremental'):
        return None
    previous = Path(cfg['init']).resolve()
    if (previous.parent.parent.parent != args.run.resolve().parent
            or not previous.is_file() or digest(previous) != binding['checkpoint_sha256']
            or mapping.get('init_sha256') != binding['checkpoint_sha256']):
        return None
    source = (args.output.parent/f'heldout_{previous.parent.parent.name}'/
              previous.parent.name/binding['condition'])
    proof = source/'native_replay.json'
    if not proof.is_file():
        return None
    receipt = json.loads(proof.read_bytes())
    if receipt['binding'] != binding:
        return None
    payloads = {name: (source/f'{name}.json').read_bytes() for name in ('episodes', 'summary')}
    if any(sha256(payload).hexdigest() != receipt[f'{name}_sha256'] for name, payload in payloads.items()):
        raise ValueError(f'S17 boundary source disagrees with its native replay receipt: {source}')
    result = json.loads(payloads['summary'])
    cases = json.loads(payloads['episodes'])
    if ([case['seed'] for case in cases] != binding['seeds'] or result['count'] != len(cases)
            or any(result[key] != sum(case[key] for case in cases)/len(cases)
                   for key in ('delivery', 'sustained'))):
        raise ValueError(f'S17 boundary source differs from its scored initial states: {source}')
    provenance = dict(receipt, source=str(source), native_receipt_sha256=digest(proof))
    payloads['shared_boundary_provenance'] = (json.dumps(provenance, indent=2)+'\n').encode()
    write_panel_files(directory, payloads)
    return result


def reuse_curriculum_zero(args, cfg, mapping, layers, checkpoint, directory):
    """Reuse the exact reference-only panel once a passed PPO checkpoint is available."""
    proof = args.run.parent/'curriculum_zero_reference_20261128.json'
    if (not proof.is_file() or cfg['method'] != 'residual'
            or cfg.get('parent') or cfg.get('init') or cfg.get('incremental') or layers is None):
        return None
    record = json.loads(proof.read_bytes())
    job = f"{cfg['material']}/{args.run.name}"
    recipe = record['eligible_jobs'].get(job)
    anchor = record['anchors'].get(mapping['mode'])
    seeds = list(args.seeds)
    if (recipe is None or anchor is None or recipe['online_steps'] != cfg['steps']
            or record['seeds'] != seeds or record['condition'] != 'nominal'
            or record['material'] != cfg['material'] or record['worker_sha256'] != digest(WORKER)
            or record['replay_sources'] != reference_replay_sources()
            or record['source_plan_sha256'] != digest(PLAN) or anchor['mapping'] != mapping['mapping']
            or (mapping['mode'] == 'recovery' and record['fit_sha256'] != mapping['fit_sha256'])):
        return None
    if anchor['qualification'] == 'same_native_replay' and mapping['mode'] == 'recovery':
        source_checkpoint = args.run.parent/'recovery_s0_base/step_000000000/params.pkl'
        if anchor['checkpoint_sha256'] != digest(source_checkpoint):
            raise ValueError('S17 shared native baseline checkpoint changed')
    elif anchor['qualification'] != 'exact_native_replay' or len(anchor.get('checked', ())) < 4:
        return None
    kernel, bias = layers[-1]
    if np.any(kernel[:, :17]) or np.any(bias[:17]):
        return None
    source = Path(anchor['path'])
    hashes = {'episodes': anchor['episodes_sha256'], 'summary': anchor['summary_sha256']}
    payloads = {}
    for name, expected in hashes.items():
        data = (source/f'{name}.json').read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f'Shared S17 initial policy source changed at {source}/{name}.json')
        payloads[name] = data
    cases, result = (json.loads(payloads[name]) for name in ('episodes', 'summary'))
    if (result['count'] != len(seeds) or [case['seed'] for case in cases] != seeds
            or any(result[key] != sum(case[key] for case in cases)/len(cases) for key in ('delivery', 'sustained'))):
        raise ValueError('Shared S17 zero policy results disagree with the case evidence')
    payloads['shared_zero_provenance'] = (json.dumps(dict(checkpoint_sha256=digest(checkpoint),
        reuse_receipt_sha256=digest(proof), source=str(source), **hashes), indent=2)+'\n').encode()
    write_panel_files(directory, payloads)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, nargs='+', required=True)
    parser.add_argument('--conditions', choices=('nominal', 'single', 'compound'), nargs='+',
                        default=['nominal', 'single', 'compound'])
    parser.add_argument('--seeds', type=int, nargs='+', default=HELDOUT)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    with lock_output(args.output.resolve()):
        evaluate_run(args, parser)


def evaluate_run(args, parser):
    record = json.loads((args.run/'s19_mapping.json').read_text())
    cfg = json.loads((args.run/'config.json').read_text())
    if (record['source_sha256'] != digest(PLAN) or record['material'] != cfg['material']
            or record['worker_sha256'] != digest(WORKER)):
        raise ValueError('Evaluation does not match the source plan and material used in training')
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.steps)) != len(args.steps):
        parser.error('Use unique resets and checkpoints')
    parent_path = Path(cfg['parent']) if cfg.get('parent') else None
    if parent_path is not None and digest(parent_path) != record['parent_sha256']:
        raise ValueError('Adaptation parent changed after training')
    parent = load_layers(parent_path)
    checkpoints = {step: args.run/f'step_{step:09d}/params.pkl' for step in args.steps}
    protocol = dict(mapping=record, steps=args.steps, conditions=args.conditions, seeds=args.seeds,
                    checkpoint_sha256={step: digest(path) for step, path in checkpoints.items()})
    protocol_path = args.output/'protocol.json'
    metrics_path = args.output/'metrics.jsonl'
    completed = {}
    if args.resume and protocol_path.is_file():
        if json.loads(protocol_path.read_text()) != json.loads(json.dumps(protocol)):
            raise ValueError('Resume must use the original seeds, conditions, weights and mapping')
        if metrics_path.exists():
            for line in metrics_path.read_text().splitlines():
                row = json.loads(line)
                step, condition = key = row['step'], row['condition']
                if key in completed or step not in checkpoints or condition not in args.conditions:
                    raise ValueError(f'Unexpected or duplicate ball score {key}')
                path = args.output/f'step_{step:09d}'/condition/'episodes.json'
                cases = json.loads(path.read_text())
                if ([case['seed'] for case in cases] != list(args.seeds)
                        or row['delivery'] != sum(case['delivery'] for case in cases)/len(cases)
                        or row['sustained'] != sum(case['sustained'] for case in cases)/len(cases)):
                    raise ValueError(f'Ball scores disagree with episode evidence at {key}')
                completed[key] = row
    else:
        args.output.mkdir(parents=True, exist_ok=args.resume)
        temporary = protocol_path.with_suffix('.tmp')
        if any(path != temporary for path in args.output.iterdir()):
            raise ValueError(f'Unbound evaluation files in {args.output}')
        temporary.write_text(json.dumps(protocol, indent=2)+'\n')
        temporary.replace(protocol_path)
    complete = args.output/'complete.json'
    if len(completed) == len(args.steps)*len(args.conditions) and complete.is_file():
        proof = json.loads(complete.read_text())
        if proof == dict(results=len(completed), episodes=len(completed)*len(args.seeds)):
            return
        raise ValueError('Saved completion does not match the verified rows')
    pool = None
    try:
        for step, checkpoint in checkpoints.items():
            layers = load_layers(checkpoint)
            for condition in args.conditions:
                if (step, condition) in completed:
                    continue
                directory = args.output/f'step_{step:09d}'/condition
                result = (reuse_curriculum_zero(args, cfg, record, layers, checkpoint, directory)
                          if step == 0 and condition == 'nominal' else None)
                binding = None
                if cfg['method'] == 'residual' and parent is None and not cfg.get('incremental'):
                    binding = replay_binding(cfg, record, protocol['checkpoint_sha256'][step], condition, args.seeds)
                    if step == 0 and result is None:
                        result = reuse_phase_boundary(args, cfg, record, binding, directory)
                if result is None:
                    if pool is None:
                        pool = PhysicsPool(dict(evaluation=True, mapping=record['mapping']), args.workers, WORKER)
                    result = evaluate(pool, plan=PLAN, material=cfg['material'], condition=condition,
                                      method=cfg['method'], layers=layers, seeds=args.seeds, directory=directory,
                                      parent=parent, incremental=cfg.get('incremental', False), traces=False)
                    if binding is not None:
                        receipt = dict(binding=binding, episodes_sha256=digest(directory/'episodes.json'),
                                       summary_sha256=digest(directory/'summary.json'))
                        write_panel_files(directory, {'native_replay': (json.dumps(receipt, indent=2)+'\n').encode()})
                row = dict(step=step, condition=condition, **result)
                completed[step, condition] = row
                temporary = metrics_path.with_suffix('.tmp')
                temporary.write_text(''.join(json.dumps(r)+'\n' for r in completed.values()))
                temporary.replace(metrics_path)
                print(step, condition, result['delivery'], result['sustained'], flush=True)
    finally:
        if pool is not None:
            pool.close()
    temporary = complete.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(results=len(completed),
        episodes=len(completed)*len(args.seeds)), indent=2)+'\n')
    temporary.replace(complete)


if __name__ == '__main__':
    main()
