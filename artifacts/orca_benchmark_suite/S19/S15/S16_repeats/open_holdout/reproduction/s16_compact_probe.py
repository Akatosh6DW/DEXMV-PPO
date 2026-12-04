"""Reproduce S16 scores with only the trajectory fields read by the frozen scorer."""

from argparse import ArgumentParser
from ctypes import CDLL
from gc import collect
from pathlib import Path
import pickle

from evaluate_s19_s16_curriculum import (BATCH, HISTORY, ROOT, SERIES, STUDY, event_metrics, make_env,
                                        native_run, read, rows_for, runner, save)
from replay_s19_s16_holdout import checked_prefix, checkpoint_network
from run_s19_guidance_history import digest
from s15_controllers import evaluator
from s19_ppo_resume import instrument

import jax
import numpy as np


FIELDS = ('active', 'released', 'substep_penetration', 'substep_forbidden', 'hold', 'alive', 'broad_hold',
          'pad_pair', 'substep_force_peak', 'requested_residual', 'cube_z', 'spawn_z')


def memory_stage(name):
    rss = next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines()
               if line.startswith('RssAnon:'))
    print(f'S16 memory {name}: {rss} KiB anonymous RSS', flush=True)


def release_initialization_memory():
    jax.clear_caches()
    collect()
    CDLL(None).malloc_trim(0)


def compact_evaluator(env, net):
    factory, _ = instrument(evaluator, (
        ('    def evaluate(params):\n', '    def evaluate(params, seeds):\n'),
        ('                return (nxt, next_alive, key), trace\n',
         '                return (nxt, next_alive, key), {key: trace[key] for key in compact_fields}\n'),
    ), compact_fields=FIELDS)
    return factory(env, net, None)


def streaming_evaluator(env, net):
    # Use the exact frozen control transition and scoring fields. Compile one
    # transition, then dispatch it without compiling an entire episode graph.
    reset = jax.jit(env.reset)
    factory, _ = instrument(evaluator, (
        ('    def evaluate(params):\n', '    def evaluate(params, reset_seed):\n'),
        ('            state = env.reset(key)\n', '            state = reset(key)\n'),
        ('                return (nxt, next_alive, key), trace\n',
         '                return (nxt, next_alive, key), {key: trace[key] for key in compact_fields}\n'),
        ('            return initial, jax.lax.scan(step, (state, jp.bool_(True),\n'
         '                jax.random.fold_in(key, 987654)), None, length=800)[1]\n',
         '            return initial, (state, jp.bool_(True), jax.random.fold_in(key, 987654)), step\n'),
        ('        return jax.vmap(episode)(jax.vmap(jax.random.PRNGKey)(jp.asarray(seeds, jp.int32)))\n',
         '        return episode(jax.random.PRNGKey(reset_seed))\n'),
        ('    return jax.jit(evaluate)\n', '    return evaluate\n'),
    ), compact_fields=FIELDS, reset=reset)
    setup = factory(env, net, None)
    compiled = None

    def evaluate(params, seeds):
        nonlocal compiled
        initial, carry, transition = setup(params, seeds[0])
        if compiled is None:
            jax.block_until_ready(carry)
            memory_stage('reset complete')
            release_initialization_memory()
            memory_stage('after reset cleanup')
            compiled = jax.jit(transition).lower(carry, None).compile()
            memory_stage('transition compiled')
        samples = {key: [] for key in FIELDS}
        for _ in range(800):
            carry, trace = compiled(carry, None)
            for key, value in jax.device_get(trace).items():
                samples[key].append(value)
        return np.asarray(initial)[None], {key: np.stack(values)[None] for key, values in samples.items()}

    return evaluate


def evaluate_one(compiled, params, seed):
    initial, trace = jax.device_get(compiled(params, np.asarray([seed], dtype=np.int32)))
    if not np.isfinite(initial).all() or not all(np.isfinite(value).all() for value in trace.values()):
        raise ValueError(f'Unexpected nonfinite value at S16 seed {seed}')
    _, episodes = runner.summarize(trace, [seed])
    event_metrics(trace, episodes, 'push960')
    return episodes[0], initial[0].tolist()


def evaluate_block(compiled, params, seeds):
    initial, trace = jax.device_get(compiled(params, np.asarray(seeds, dtype=np.int32)))
    if not np.isfinite(initial).all() or not all(np.isfinite(value).all() for value in trace.values()):
        raise ValueError(f'Unexpected nonfinite S16 values at block {seeds[0]}')
    _, episodes = runner.summarize(trace, seeds)
    event_metrics(trace, episodes, 'push960')
    return episodes, initial.tolist()


def main(base, stream, batched=False):
    if stream:
        memory_stage('imports complete')
    for path, fingerprint in read(HISTORY/'provenance.json')['source_sha256'].items():
        if digest(ROOT/path) != fingerprint:
            raise ValueError(f'Frozen S16 source changed: {path}')
    seeds = read(STUDY/'S15/F01_registered/protocol.json')['heldout_seeds']
    folder = base/'residual/open/p1/push960/step_000010240'
    if (folder/'episodes.json').is_file():
        print('S16 first open residual late panel already published', flush=True)
        return
    path = folder/'replay_progress.json'
    run, cfg, model, reference = native_run('residual', 1, rows_for(SERIES['open']), seeds)
    checkpoint = run/'step_000010240'/'params.pkl'
    binding = dict(checkpoint_sha256=digest(checkpoint), run_config_sha256=digest(run/'run_config.json'),
                   condition='push960', seeds=seeds, backend='cpu', batch=BATCH,
                   source_sha256=digest(ROOT/'scripts'/'evaluate_s19_s16_curriculum.py'), standard_open_reset=True)
    episodes, initial = checked_prefix(path, binding)
    if len(episodes) != 48:
        raise ValueError('Expected the registered S16 48-case prefix')
    full_anchor = read(base/'push960_initial_qpos.json')
    env = make_env('S07', model, 'residual', reference, condition='push960',
                   pad_shaping=cfg['pad_shaping'], height_weight=cfg['height_weight'])
    if stream:
        memory_stage('environment loaded')
    release_initialization_memory()
    if stream:
        memory_stage('after environment cleanup')
    net, _ = checkpoint_network(env, 0, .1)
    compiled = streaming_evaluator(env, net) if stream else compact_evaluator(env, net)
    params = pickle.loads(checkpoint.read_bytes())
    if batched:
        proof_path = folder/'compact_batch_proof.json'
        proof = dict(binding=binding, fields=list(FIELDS), verified_seeds=seeds[:BATCH],
                     prefix_sha256=digest(path), source_sha256=digest(Path(__file__)))
        if proof_path.is_file():
            if read(proof_path) != proof:
                raise ValueError('S16 compact qualification does not match the saved inputs')
        else:
            archived, resets = evaluate_block(compiled, params, seeds[:BATCH])
            for index, (row, qpos) in enumerate(zip(archived, resets, strict=True)):
                if row != episodes[index] or qpos != initial[index] or qpos != full_anchor[index]:
                    difference = {key: (episodes[index].get(key), value) for key, value in row.items()
                                  if value != episodes[index].get(key)}
                    raise ValueError(f'Different compact batch score for S16 seed {seeds[index]}: {difference}')
            save(proof_path, proof, freeze=True)
            print(f'Identical first frozen S16 batch for {BATCH} resets', flush=True)
        tail, tail_resets = evaluate_block(compiled, params, seeds[len(episodes):])
        if tail_resets != full_anchor[len(episodes):] or [row['seed'] for row in tail] != seeds[len(episodes):]:
            raise ValueError('S16 compact continuation does not match frozen initial states')
        save(folder/'episodes.json', dict(binding=binding, initial_qpos=full_anchor, episodes=episodes+tail), freeze=True)
        print('Published the registered 64-case S16 panel', flush=True)
        return
    prefix = 'stream' if stream else 'compact'
    proof_path = folder/f'{prefix}_prefix_proof.json'
    proof_key = dict(binding=binding, fields=FIELDS, compiled_reset_count=1, stream=stream,
                     source_sha256=digest(Path(__file__)))
    proof_key = dict(proof_key, fields=list(FIELDS))
    tested = read(proof_path)['verified'] if proof_path.is_file() else []
    if proof_path.is_file() and read(proof_path)['contract'] != proof_key:
        raise ValueError('Compact qualification uses different validation code or inputs')
    select = [0, 5, 17, 31, 33, 47]
    if tested != select[:len(tested)]:
        raise ValueError('Incomplete compact validation prefix was corrupted')
    for index in select[len(tested):]:
        row, qpos = evaluate_one(compiled, params, seeds[index])
        if row != episodes[index] or qpos != initial[index] or qpos != full_anchor[index]:
            difference = {key: (episodes[index].get(key), value) for key, value in row.items()
                          if value != episodes[index].get(key)}
            raise ValueError(f'Different compact trajectory score for reset {seeds[index]}: {difference}')
        tested.append(index)
        save(proof_path, dict(contract=proof_key, verified=tested))
        print(f'Identical frozen S16 episode for reset {seeds[index]}', flush=True)

    tail_path = folder/f'{prefix}_tail.json'
    tail = read(tail_path)['episodes'] if tail_path.is_file() else []
    if tail_path.is_file() and read(tail_path)['contract'] != proof_key:
        raise ValueError('Compact continuation used different checkpoint or validation code')
    if [row['seed'] for row in tail] != seeds[48:48+len(tail)]:
        raise ValueError('Compact continuation does not match the frozen reset order')
    for index in range(48+len(tail), len(seeds)):
        row, qpos = evaluate_one(compiled, params, seeds[index])
        if qpos != full_anchor[index]:
            raise ValueError(f'Different paired reset for S16 case {seeds[index]}')
        tail.append(row)
        save(tail_path, dict(contract=proof_key, episodes=tail))
        print(f'Committed S16 compact suffix at {48+len(tail)}/{len(seeds)}', flush=True)

    combined = episodes+tail
    if len(combined) != len(seeds):
        raise ValueError('Incomplete physical continuation')
    save(folder/'episodes.json', dict(binding=binding, initial_qpos=full_anchor, episodes=combined), freeze=True)
    print('Published S16 registered panel after exact qualification', flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('--stream', action='store_true')
    variant.add_argument('--batched', action='store_true')
    args = parser.parse_args()
    main(args.base, args.stream, args.batched)
