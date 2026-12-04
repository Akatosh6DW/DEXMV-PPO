"""Commit each complete native-worker group of an S19 S12 held-out replay."""

from fcntl import flock, LOCK_EX
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from run_s12_job import digest, enrich_episode, evaluate
from s19_ppo_resume import instrument


JOURNAL = 'evaluation_progress.json'
SOURCES = (
    'evaluate_s12_checkpoint.py', 'orca_native_physics.py', 'orca_s12_env.py', 'run_s12_job.py',
    's12_physics_worker.py', 's12_soft.py', 's19_ppo_resume.py', 's19_s12_entry.py', 's19_s12_eval_resume.py',
)


def write_text(path, content):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(content)
    temporary.replace(path)


def write_json(path, data):
    write_text(path, json.dumps(data, indent=2)+'\n')


def read_json(path):
    return json.loads(path.read_text())


def write_trace(path, trace):
    temporary = path.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **trace)
    temporary.replace(path)


def run_resumable(output, meta, model_xml, cfg, env, net, params, *, reference):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name(f'.{output.name}.journal.lock').open('a') as lock:
        flock(lock, LOCK_EX)
        evaluate_groups(output, meta, model_xml, cfg, env, net, params, reference=reference)


def evaluate_groups(output, meta, model_xml, cfg, env, net, params, *, reference):
    sources = Path(__file__).resolve().parent
    identity = dict(configuration=meta, source_sha256={filename: digest(sources/filename) for filename in SOURCES})
    workers = meta['physics_workers']
    seeds = list(range(meta['eval_start'], meta['eval_start']+meta['eval_count']))
    if not seeds or env.native.pool is None or len(env.native.pool.processes) != workers:
        raise ValueError('Resuming S12 requires the registered seeds and native-worker group size')
    if sha256(model_xml.encode()).hexdigest() != meta['model_sha256']:
        raise ValueError('The resumed S12 model changed')

    output.mkdir(parents=True, exist_ok=True)
    journal = output/JOURNAL
    preview = output/f'trajectory_{seeds[0]}.npz'
    state = dict(identity=identity, rows=[], first_trace_sha256=None)
    if journal.is_file():
        state = read_json(journal)
        if state['identity'] != identity:
            raise ValueError('Resumable S12 replay does not match its original inputs')
    else:
        if any(output.iterdir()):
            raise ValueError('Resumable replay cannot overwrite an untracked output')
        write_json(journal, state)

    rows = state['rows']
    if ([row['seed'] for row in rows] != seeds[:len(rows)]
            or (len(rows) != len(seeds) and len(rows) % workers)
            or (rows and digest(preview) != state['first_trace_sha256'])):
        raise ValueError('Resumable S12 replay contains a damaged group or first trajectory')
    model = output/'model.xml'
    configuration = output/'evaluation_config.json'
    if model.is_file() and digest(model) != meta['model_sha256']:
        raise ValueError('The saved S12 model changed')
    if configuration.is_file() and read_json(configuration) != meta:
        raise ValueError('The saved S12 configuration changed')
    write_text(model, model_xml)
    write_json(configuration, meta)

    def commit_group(episodes, traces):
        start = len(rows)
        expected = seeds[start:start+workers]
        if [row['seed'] for row in episodes] != expected:
            raise ValueError('S12 replay group was returned out of order')
        ready = [dict(enrich_episode(row, trace, cfg), initial_offset_m=trace['offset'][0].tolist())
                 for row, trace in zip(episodes, traces, strict=True)]
        if start == 0:
            write_trace(preview, traces[0])
            state['first_trace_sha256'] = digest(preview)
        rows.extend(ready)
        write_json(journal, state)
        print('S12_GROUP_COMMITTED', len(rows), '/', len(seeds), flush=True)

    if len(rows) < len(seeds):
        resumed, _ = instrument(evaluate, (
            ('    return episodes, traces\n',
             '        commit_group(episodes, traces)\n'
             '        episodes.clear()\n'
             '        traces.clear()\n'
             '    return episodes, traces\n'),
        ), commit_group=commit_group)
        resumed(env, net, params, np.asarray(seeds[len(rows):]), reference=reference)
    if len(rows) != len(seeds):
        raise ValueError('Resumable S12 replay stopped before all registered seeds were committed')
    summary = dict(status='completed', count=len(rows),
                   success15=float(np.mean([row['success15'] for row in rows])),
                   physical_success15=float(np.mean([row['physical_success15'] for row in rows])),
                   hold_sec=float(np.mean([row['best_hold_sec'] for row in rows])),
                   strain_max=max(row['max_principal_strain'] for row in rows),
                   depth_max=max(row['max_penetration_m'] for row in rows))
    write_json(output/'episodes.json', rows)
    write_json(output/'summary.json', summary)
    print('DONE', json.dumps(summary), flush=True)
