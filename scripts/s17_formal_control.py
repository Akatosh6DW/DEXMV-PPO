"""Common S17 controller math and preregistered task conditions."""

import numpy as np

from s17_ball import DT, END_SEC, FRICTION, RESIDUAL_BOUND

BASE_STEPS = 163_840
PUSH_STEPS = 61_440
INTERVAL = 10_240
COURSE_STEPS = 20_480
METHODS = ("pure", "bc", "residual")
MATERIALS = ("rigid", "soft")
REPLICATES = (0, 1, 2)
MATERIAL = {
    "rigid": dict(preload=.5, timestep=.001, young=None, damping=.002, push=3.75, triple=2.25),
    "soft": dict(preload=.25, timestep=.001, young=10_000., damping=.00025, push=.8, triple=.5),
}
DEV_SEEDS = tuple(range(171000, 171008))
HELDOUT = tuple(range(172000, 172064))
TEACHER_SEEDS = tuple(range(170000, 170032))
BASE_EVAL = (0, 10_240, 20_480, 40_960, 81_920, BASE_STEPS)
PUSH_EVAL = (0, 20_480, 40_960, PUSH_STEPS)
COURSE = (.05, .18, 1.)
COMPOUND_FRICTION = .6*FRICTION
GATE_EARLIEST = 5.70
GATE_SPEED = .035
MOTION_COLUMNS = slice(54, 56)
INCREMENT_BOUND = .06
SINGLE = (123, 2)  # Zero-based control intervals, 6.15–6.25 seconds.
TRIPLE_STARTS = (117, 138, 159)
TRIPLE_DIRECTIONS = ((1., 0., 0.), (0., 1., 0.), (-1., 0., 0.))


def compound_schedule(material):
    amplitude = MATERIAL[material]["triple"]
    return tuple((step, 2, tuple(amplitude*x for x in direction))
                 for step, direction in zip(TRIPLE_STARTS, TRIPLE_DIRECTIONS))


def gain(previous, state, tick, xp=np):
    motion = xp.linalg.norm(state[MOTION_COLUMNS]) >= GATE_SPEED
    return xp.maximum(previous, ((tick*DT >= GATE_EARLIEST) & motion).astype(xp.float32))


def compose(base, action, latch, scale, xp=np):
    requested = RESIDUAL_BOUND*latch*xp.clip(action, -1., 1.)
    combined = xp.clip(base+requested/scale, -1., 1.)
    return combined, requested, (combined-base)*scale


def grade(rows, planned=()):
    """Score strict possession, full-episode quality, and event-local recovery."""
    from s17_ball import MAX_FORCE, MAX_PENETRATION, MAX_STRAIN

    good = np.array([r["valid"] for r in rows], bool)
    full = len(rows) == round(END_SEC/DT) and rows[-1]["alive"]
    full_quality = all(r["peak_force_n"]<=MAX_FORCE and r["depth_m"]<=MAX_PENETRATION
                       and r["strain"]<=MAX_STRAIN and r["forbidden_force_n"]<.02
                       and r["min_volume"]>.05 for r in rows)
    events = []
    for k, (start, duration, vector) in enumerate(planned):
        end = start+duration
        stop = planned[k+1][0] if k+1 < len(planned) else round(END_SEC/DT)
        expected = np.asarray(vector)*DT
        applied = len(rows)>=end and all(np.allclose(r["impulse_ns"], expected, atol=1e-9, rtol=1e-8)
                                         for r in rows[start:end])
        ready = bool(start>=4 and len(good)>=start and good[start-4:start].all())
        recovered = next((i for i in range(end, min(end+12, stop-6)+1)
                          if len(good)>=stop and good[i:stop].all()), None)
        events.append(dict(start_sec=start*DT, duration_sec=duration*DT, force_world_n=list(vector),
                           ready=ready, applied=applied,
                           recovery_sec=None if recovered is None else (recovered-end)*DT,
                           sustained=ready and applied and recovered is not None))
    strict_hold = full and rows[-1]["hold_sec"] >= 3.-1e-8
    return dict(strict_hold=bool(strict_hold), full_quality=bool(full_quality),
                delivery=bool(strict_hold and full_quality), events=events,
                sustained=bool(full and full_quality and planned and all(e["sustained"] for e in events)))
