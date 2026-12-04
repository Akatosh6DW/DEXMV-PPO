"""Resume the original S13 directional probes with one compiled scene resident."""

from argparse import ArgumentParser
from fcntl import LOCK_EX, flock
import json
from pathlib import Path
import sys
from unittest.mock import patch

from resume_s19_s13_e1 import release, write_json
import run_s19_s13 as study
from s13_runtime import digest, write_csv
from s19_ppo_resume import instrument


class Checkpoint:
    def __init__(self, output, key, streams):
        self.output = output
        self.path = output/'directional_commits'/f'{key}.json'
        self.streams = streams
        self.offsets = {name: len(rows) for name, rows in streams.items()}

    def new_rows(self, name):
        return self.streams[name][self.offsets[name]:]

    def restore(self):
        if not self.path.is_file():
            return False
        packet = json.loads(self.path.read_text())
        if (packet['rows'].keys() != self.streams.keys()
                or any(digest(self.output/path) != expected for path, expected in packet['files'].items())):
            raise ValueError(f'Directional checkpoint artifacts changed at {self.path}')
        for name, rows in self.streams.items():
            rows.extend(packet['rows'][name])
        return True

    def commit(self, files=()):
        paths = {str(path): digest(self.output/path) for path in files}
        write_json(self.path, dict(rows={name: self.new_rows(name) for name in self.streams}, files=paths))


def probe_files(anchor, pairs, extend):
    folders = ('traces', 'long_traces') if extend else ('traces',)
    return [f'{folder}/{anchor}_d{direction}_s{sign}.csv'
            for folder in folders for direction, sign in pairs]


SEARCH_SWITCH = (
    '                if key not in runtimes:\n'
    '                    rt=Runtime(task,**condition);runtimes[key]=rt\n'
    '                    costs.append(dict(task=task,split=split,stage="compile",control_steps=0,\n'
    '                                      physics_substeps=0,wall_time_s=rt.compile_sec))\n'
    '                rt=runtimes[key];accepted=0',
    '                unit = checkpoint(f"acquire_{task}_{split}_{category}", anchors=anchors, costs=costs)\n'
    '                if unit.restore():\n'
    '                    recovered = unit.new_rows("anchors")\n'
    '                    if len(recovered) != quota:\n'
    '                        raise ValueError("Incomplete S13 anchor group checkpoint")\n'
    '                    seen.update((task, item["eval_seed"], item["anchor_step"], key[1]) for item in recovered)\n'
    '                    continue\n'
    '                if key != runtime_key:\n'
    '                    del rt\n'
    '                    release()\n'
    '                    rt=Runtime(task,**condition);runtime_key=key\n'
    '                    costs.append(dict(task=task,split=split,stage="compile",control_steps=0,\n'
    '                                      physics_substeps=0,wall_time_s=rt.compile_sec))\n'
    '                accepted=0',
)
PROBE_SWITCH = (
    '        rt=runtimes[(task,json.dumps(entry["condition"],sort_keys=True))]',
    '        unit = checkpoint(f"probe_{aid}", costs=costs, rollouts=rollouts, labels=labels,\n'
    '                          extensions=extensions, repeats=repeats)\n'
    '        if unit.restore():\n'
    '            continue\n'
    '        condition=entry["condition"]\n'
    '        key=(task,json.dumps(condition,sort_keys=True))\n'
    '        if key != runtime_key:\n'
    '            del rt\n'
    '            release()\n'
    '            rt=Runtime(task,**condition);runtime_key=key\n'
    '            costs.append(dict(task=task,split=split,stage="probe_recompile",control_steps=0,\n'
    '                              physics_substeps=0,wall_time_s=rt.compile_sec))',
)
VALIDATION_SWITCH = (
    '            key=json.dumps(condition,sort_keys=True)\n'
    '            if key not in cache:\n'
    '                cache[key]=Runtime(task,**condition)\n'
    '                costs.append(dict(task=task,stage="compile",control_steps=0,physics_substeps=0,wall_time_s=cache[key].compile_sec))\n'
    '            rt=cache[key];accepted=0\n'
    '            for seed in range(start,start+30):',
    '            key=(task,json.dumps(condition,sort_keys=True))\n'
    '            accepted=0\n'
    '            for seed in range(start,start+30):\n'
    '                unit=checkpoint(f"validation_{task}_{category}_{seed}", anchors=anchors, costs=costs,\n'
    '                                rollouts=rollouts, labels=labels, long=long)\n'
    '                if unit.restore():\n'
    '                    accepted += len(unit.new_rows("anchors"))\n'
    '                    if accepted == 4:break\n'
    '                    continue\n'
    '                if key != runtime_key:\n'
    '                    del rt\n'
    '                    release()\n'
    '                    rt=Runtime(task,**condition);runtime_key=key\n'
    '                    costs.append(dict(task=task,stage="compile",control_steps=0,\n'
    '                                      physics_substeps=0,wall_time_s=rt.compile_sec))',
)
SEAMS = {
    'E2': (
        ('args.output.mkdir(parents=True,exist_ok=False)', 'args.output.mkdir(parents=True,exist_ok=True)'),
        ('    runtimes={}', '    rt=None\n    runtime_key=None'), SEARCH_SWITCH, PROBE_SWITCH,
        ('                print("acquired",task,split,category,accepted,flush=True)',
         '                unit.commit(item["snapshot"] for item in unit.new_rows("anchors"))\n'
         '                print("acquired",task,split,category,accepted,flush=True)'),
        ('        print("probed",aid,flush=True)',
         '        unit.commit(probe_files(aid, pairs, extend))\n        print("probed",aid,flush=True)'),
        ('    write_json(args.output/"summary.json",',
         '    publish(args.output, costs, rollouts, labels, extensions, repeats)\n'
         '    write_json(args.output/"summary.json",'),
    ),
    'E2_validation': (
        ('a.output.mkdir(parents=True,exist_ok=False)', 'a.output.mkdir(parents=True,exist_ok=True)'),
        ('    for task in ("S07","S08"):\n        cache={}',
         '    rt=None\n    runtime_key=None\n    for task in ("S07","S08"):'),
        VALIDATION_SWITCH,
        ('                if not found:continue',
         '                if not found:\n                    unit.commit()\n                    continue'),
        ('                for d,sign in [(-1,0)]+[(d,s) for d in range(4) for s in (1,-1)]:',
         '                pairs=[(-1,0)]+[(d,s) for d in range(4) for s in (1,-1)]\n'
         '                for d,sign in pairs:'),
        ('                print("validated",aid,"seed",seed,flush=True)',
         '                unit.commit([entry["snapshot"], *probe_files(aid, pairs, extend)])\n'
         '                print("validated",aid,"seed",seed,flush=True)'),
        ('    write_json(a.output/"summary.json",',
         '    publish(a.output, costs, rollouts, labels, long)\n'
         '    write_json(a.output/"summary.json",'),
    ),
}


def publish(output, costs, rollouts, labels, long, repeats=()):
    # Regenerate the consolidated CSVs if the last physical unit was already committed.
    for name, rows in (('throughput', costs), ('probe_rollouts', rollouts), ('direction_labels', labels),
                       ('long_outcomes', long), ('repeat_labels', repeats)):
        if rows:
            write_csv(output/f'{name}.csv', rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=tuple(SEAMS), required=True)
    args = parser.parse_args()
    stage = args.stage
    output = study.OUTPUT/stage
    module, _ = study.stage_command(stage, output)
    original = module.main
    manifest = output/'directional_commits'/'binding.json'

    def one_scene():
        sources = (Path(__file__), Path(module.__file__), Path(__file__).with_name('run_s13_e2.py'),
                   Path(__file__).with_name('s13_runtime.py'), study.ARCHIVE/'E1/disturbance_protocol.yaml',
                   study.OUTPUT/f'{stage}_controller_plan.json')
        binding = {path.name: digest(path) for path in sources}
        if manifest.is_file() and json.loads(manifest.read_text()) != binding:
            raise ValueError(f'Directional checkpoint binding changed: {manifest}')
        write_json(manifest, binding)

        def checkpoint(key, **streams):
            return Checkpoint(output, key, streams)

        probe, _ = instrument(original, SEAMS[stage], release=release, checkpoint=checkpoint,
                              probe_files=probe_files, publish=publish, write_json=write_json)
        probe()

    registered, _ = instrument(study.main, (
        ('    if directory.exists():\n', '    if directory.exists() and not manifest.is_file():\n'),
    ), manifest=manifest)
    study.OUTPUT.mkdir(parents=True, exist_ok=True)
    with (output.with_suffix('.lock').open('a') as lock,
          patch.object(module, 'main', one_scene),
          patch.object(sys, 'argv', [str(study.__file__), '--stage', stage])):
        flock(lock, LOCK_EX)
        registered()


if __name__ == '__main__':
    main()
