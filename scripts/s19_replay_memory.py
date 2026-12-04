"""Memory admission and pressure protection for overlapping S19 replay workers."""

from fcntl import LOCK_EX, LOCK_NB, LOCK_UN, flock
from time import sleep


REPLAY_WATCHDOG_MARGIN_BYTES = 64 * 1024**2


def replay_waiter(directory, unit):
    try:
        with (directory/f'{unit}.waiting').open('r') as marker:
            flock(marker, LOCK_EX | LOCK_NB)
    except BlockingIOError:
        return True
    except FileNotFoundError:
        pass
    return False


def wait_for_replay_memory(directory, unit, peers, admission, label):
    """Reserve a worker's planned allocation before any peer can reserve its own."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'admission.lock').open('a') as gate, (directory/f'{unit}.waiting').open('a') as marker:
        flock(gate, LOCK_EX)
        flock(marker, LOCK_EX | LOCK_NB)
        stable, previous = 0, None
        while True:
            waiting = {peer for peer in peers if replay_waiter(directory, peer)}
            ready, status = admission(waiting)
            if waiting:
                status += f' waiting_peers={",".join(sorted(waiting))}'
            if ready or status != previous:
                print(f'{label}: {status}', flush=True)
            stable = stable+1 if ready else 0
            previous = status
            if stable == 3:
                # Closing the waiting marker under the gate makes the next check reserve this worker.
                return
            flock(gate, LOCK_UN)
            sleep(5 if ready else 25)
            flock(gate, LOCK_EX)


def replay_pressure(available_kib, pressure, used_bytes, pressure_since, now, *,
                    reserve_kib, headroom_kib, cap_bytes, low_headroom_pressure):
    high_pressure = pressure >= .50
    low_headroom = available_kib < reserve_kib + headroom_kib
    track_pressure = high_pressure or (low_headroom and pressure >= low_headroom_pressure)
    if not track_pressure:
        pressure_since = None
    elif pressure_since is None:
        pressure_since = now
    delay = 2.5 if high_pressure else 4.
    persistent = pressure_since is not None and now-pressure_since >= delay
    yield_now = (available_kib < reserve_kib or used_bytes >= cap_bytes-REPLAY_WATCHDOG_MARGIN_BYTES or pressure >= 1.
                 or (high_pressure and available_kib < reserve_kib + 2*headroom_kib))
    return pressure_since, yield_now or persistent
