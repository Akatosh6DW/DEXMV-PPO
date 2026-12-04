"""Resume the two registered S16 wide-approach training controls."""

from os import EX_TEMPFAIL
from pathlib import Path
from shutil import disk_usage
from time import sleep

import schedule
from run_s19_s16_curriculum import OUTPUT
from s15_first_repeat import run_repeat
from staged_s05_overlap import S16_WIDE_TRAIN_LIMIT, S16_WIDE_TRAIN_UNIT, admission


PEERS = {'dexmv-s19-s15-early-repeat.service': 1536 * 1024**2,
         'dexmv-s19-s16-compact-nominal.service': 704 * 1024**2}
RESERVE_KIB = 2304 * 1024


def main():
    group = schedule.PARENT_GROUP
    limit = S16_WIDE_TRAIN_LIMIT
    if (group.name != S16_WIDE_TRAIN_UNIT or int((group/'memory.max').read_text()) != limit*1024**2
            or (group/'memory.swap.max').read_text().strip() != '0'):
        raise ValueError('Expected the isolated S16 wide-approach memory allocation')
    for arm, run_root in (('residual', OUTPUT/'residual'), ('ppo', OUTPUT)):
        summary = run_root/'S16_C03_approach_s170101'/'summary.json'
        parent = run_root/'S16_C02_near_s170101'
        if not (parent/'summary.json').is_file() or not (parent/'step_000020480'/'params.pkl').is_file():
            raise ValueError(f'S16 {arm} wide approach is missing its registered parent')
        consecutive = 0
        last_status = None
        while not summary.is_file():
            ready, status = admission(limit, RESERVE_KIB, PEERS)
            if disk_usage(OUTPUT).free < 1024**3:
                ready, status = False, 'waiting for 1 GiB of disk space'
            if status != last_status or ready:
                print(arm, status, flush=True)
                last_status = status
            consecutive = consecutive+1 if ready else 0
            if consecutive == 3:
                params = ('scripts/run_s19_s16_curriculum.py', '--series', 'approach-wide', '--arm', arm)
                result = run_repeat(group, params, limit, resume_base=True)
                if result and result != EX_TEMPFAIL:
                    return result
                if not result and not summary.is_file():
                    raise RuntimeError(f'S16 {arm} wide approach exited without a summary')
                consecutive = 0
            if not summary.is_file():
                sleep(5 if ready else 20)
        print(arm, 'completed', summary.relative_to(OUTPUT), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
