from collections import defaultdict
import json
from pathlib import Path
import sys
from time import monotonic, sleep, time

GROUP = Path('/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/dexmv-s19-s12-batch-probe.service')
ROLES = (('s12_physics_worker.py','physics'), ('s19_s12_entry.py','policy_evaluator'),
         ('s12-nominal-holdout.py','batch_parent'))


def sample():
    current = int((GROUP/'memory.current').read_text())
    events = dict(x.split() for x in (GROUP/'memory.events').read_text().splitlines())
    roles = defaultdict(list)
    for pid in (GROUP/'cgroup.procs').read_text().splitlines():
        proc = Path('/proc')/pid
        try:
            cmd = (proc/'cmdline').read_bytes().split(b'\0')
            role = next((role for script, role in ROLES
                         if any(arg.rsplit(b'/',1)[-1] == script.encode() for arg in cmd)), None)
            if role is None:
                continue
            counters = {}
            with (proc/'smaps_rollup').open() as stream:
                for row in stream:
                    name = row.split(':',1)[0]
                    if name in ('Pss', 'Pss_Anon', 'SwapPss'):
                        counters[name] = int(row.split()[1])
            if counters.keys() != {'Pss', 'Pss_Anon', 'SwapPss'}:
                continue
        except (OSError, ProcessLookupError):
            continue
        roles[role].append(counters)
    return dict(when_unix=time(), group_bytes=current, oom_kill=int(events['oom_kill']),
                roles={role:dict(processes=len(records),
                                 **{name:sum(row[name] for row in records) for name in ('Pss','Pss_Anon','SwapPss')})
                       for role, records in roles.items()})


def run(output):
    start = monotonic()
    started = False
    empty = 0
    peak = 0
    with output.open('a') as stream:
        for _ in range(3600):
            try:
                row = sample()
            except FileNotFoundError:
                if started:
                    break
                sleep(2)
                continue
            if 'policy_evaluator' in row['roles']:
                started = True
                empty = 0
                peak = max(peak, row['group_bytes'])
            elif started:
                empty += 1
            if started:
                stream.write(json.dumps(row)+'\n')
                stream.flush()
            if empty >= 5 or monotonic()-start >= 7200:
                break
            sleep(2)
    print(json.dumps(dict(observed_policy_evaluator=started, largest_sampled_group_bytes=peak)), flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
