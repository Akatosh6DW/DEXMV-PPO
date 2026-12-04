"""Continue the registered S03 mechanism replays alongside bounded training."""

from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock
from os import getenv
from time import sleep
from unittest.mock import patch

import run_s19_early_cube as cube
import schedule
from s15_first_repeat import S16_PEER, S16_CAP, gate_waiters
from staged_s05_overlap import admission


S15_PEER = 'dexmv-s19-s15-early-repeat.service'
PARTNERS = {S15_PEER: 1536*1024**2, **S16_CAP}


def admit_controls(stage, minimum):
    group = schedule.PARENT_GROUP
    if (stage != cube.CONTROLS_STAGE or group.name != cube.S03_CONTROLS_ISOLATED_UNIT
            or not cube.no_swap_replay(group) or getenv(cube.S03_REPLAY_MINIMUM_ENV) != str(minimum)):
        raise ValueError('Use the registered S03 controls service and zero-swap budget')
    desktop, forecast, _ = cube.active_zero_swap_budget(group)
    _, cap = cube.S03_ZERO_SWAP_LIMITS[group.name]
    if minimum != desktop+forecast or cube.s03_replay_cap_kib(group, minimum) != cap:
        raise ValueError('S03 controls memory allocation differs from its registered bound')

    gate = schedule.REPLAY_ADMISSION_DIRECTORY/'admission.lock'
    previous = None
    stable = 0
    with gate.open('a') as lock:
        while True:
            try:
                flock(lock, LOCK_EX | LOCK_NB)
                own_lock = True
            except BlockingIOError:
                own_lock = False
            try:
                partner_lock, waiting = gate_waiters(gate, tuple(PARTNERS), ('dexmv-s19-s02-repeat-isolated.service',))
                # The waiting worker’s anonymous pages are already charged to MemAvailable.
                pages = dict(row.split() for row in (group/'memory.stat').read_text().splitlines())
                cold_mib = max(0, (cap-int(pages['anon'])//1024+1023)//1024)
                ready, status = admission(cold_mib, desktop, PARTNERS, waiting=waiting)
                ready = ready and (own_lock or partner_lock)
                stable = stable+1 if ready else 0
                status += f' shared_gate={own_lock or partner_lock}'
                if ready or status != previous:
                    print('S03 controls admission:', status, flush=True)
                previous = status
                if stable >= 3:
                    return
            finally:
                if own_lock:
                    flock(lock, LOCK_UN)
            sleep(5 if ready else 15)


if __name__ == '__main__':
    with patch.object(cube, 'admit_isolated', admit_controls):
        cube.main()
