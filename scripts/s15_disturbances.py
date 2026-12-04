"""Independent multi-pulse physics and event metrics for S15 development.

Historical environment files stay unchanged. A native callback reads restored
simulation time, not mutable wall time or state shared between episodes.
"""

import numpy as np

from orca_s06_env import CylinderPhysics
from mujoco_playground._src import wrapper

SCHEDULES = {
    "single_x": ((200, 4, (9.6, 0., 0.)),),
    "late_y": ((360, 4, (0., 9.6, 0.)),),
    "triple6": ((160, 4, (6., 0., 0.)), (320, 4, (0., 6., 0.)), (480, 4, (-6., 0., 0.))),
}


def validate_schedule(pulses, horizon=800):
    if not pulses:
        raise ValueError("Require at least one planned disturbance")
    previous_end = 0
    for start, duration, vector in pulses:
        if type(start) is not int or type(duration) is not int or start < 60 or duration <= 0:
            raise ValueError("Pulses must follow support withdrawal on integer control intervals")
        force = np.asarray(vector, float)
        if force.shape != (3,) or not np.isfinite(force).all() or not 0 < np.linalg.norm(force) <= 12:
            raise ValueError("Invalid pulse force")
        if start < previous_end or start+duration+100 > horizon:
            raise ValueError("Overlapping pulse or insufficient recovery horizon")
        previous_end = start+duration+100
    return tuple(pulses)


def force_at_step(step, pulses):
    return next((np.asarray(f, float) for start, duration, f in pulses
        if start <= step < start+duration), np.zeros(3))


class ScheduledPhysics(CylinderPhysics):
    def __init__(self, *args, pulses, control_dt, **kwargs):
        self.pulses = validate_schedule(pulses)
        self.control_dt = float(control_dt)
        super().__init__(*args, **kwargs)

    def _single(self, mode, *arrays):
        if mode == "forced_step":
            words, ctrl, mocap, _ = arrays
            restored = self.restore(words)
            step = int(round(restored.time/self.control_dt))
            arrays = (words, ctrl, mocap, force_at_step(step, self.pulses))
        return super()._single(mode, *arrays)


class ScheduledDisturbance(wrapper.Wrapper):
    def __init__(self, env, schedule):
        super().__init__(env)
        if schedule not in SCHEDULES:
            raise ValueError("Unregistered schedule")
        self.schedule = schedule
        self.pulses = validate_schedule(SCHEDULES[schedule])
        env.native = ScheduledPhysics(env.mj_model, np.asarray(env.sensor_membership),
            env.contact_cone, env.n_substeps, env._forbidden_gids, True,
            pulses=self.pulses, control_dt=env.dt)

    def step(self, state, action):
        nxt = self.env.step(state, action)
        # The inherited single-pulse scheduler is overridden at the native
        # boundary. Expose what physics really received, not its old request.
        return nxt.replace(info=dict(nxt.info, applied_push=nxt.data.external_force))


def multi_event_metrics(trace, episodes, pulses):
    pulses = validate_schedule(pulses)
    for i, episode in enumerate(episodes):
        valid = (trace["hold"][i] > 0) & trace["alive"][i].astype(bool)
        active = trace["active"][i].astype(bool)
        if len(valid) != 800:
            raise ValueError("Expected a full forty-second evaluation")
        expected = np.stack([force_at_step(s, pulses) for s in range(800)])
        np.testing.assert_allclose(trace["applied_force"][i][active], expected[active], atol=1e-6)
        clean = not episode["forbidden"] and episode["penetration_m"] <= .003
        events = []
        for j, (start, duration, force) in enumerate(pulses):
            end = start+duration
            stop = pulses[j+1][0] if j+1 < len(pulses) else len(valid)
            eligible = bool(valid[start-1])
            recovered = next((s for s in range(end, end+61) if valid[s:s+40].all()), None)
            sustained = eligible and recovered is not None and bool(valid[recovered:stop].all())
            events.append(dict(start_sec=start*.05, duration_sec=duration*.05,
                force_world_n=list(force), eligible=eligible,
                pulse_fully_applied=bool(active[start:end].all()),
                recovery_delay_sec=(recovered-end)*.05 if recovered is not None else None,
                sustained_to_next_event_or_end=sustained))
        episode.update(planned_events=events, clean_multi_event_success=bool(clean and
            all(e["pulse_fully_applied"] and e["sustained_to_next_event_or_end"] for e in events)))
    return dict(clean_multi_event_success=float(np.mean([e["clean_multi_event_success"] for e in episodes])),
        actual_eval_steps=int(np.sum(trace["active"])))
