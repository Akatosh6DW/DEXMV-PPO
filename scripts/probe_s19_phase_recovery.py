"""Check whether phase-conditioned counterfactual recovery labels vary with action bounds."""

from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

# This import sets up the in-tree simulation environment.
from s19_cube_retarget import CAPS, CANDIDATES, EPISODE, candidate_references, labeler

import jax
import jax.numpy as jp
import numpy as np

from orca_suite_env import BENCHMARKS, OrcaSuiteGrasp
from prepare_hic_orca_object import digest
from s19_fixed_tasks import PAD_TASKS, TASKS, fixed_env
from s19_ppo_resume import instrument


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=tuple(TASKS))
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--candidate', nargs='+', type=int, choices=range(len(CANDIDATES)), required=True)
    parser.add_argument('--push-tick', nargs='+', type=int, required=True)
    parser.add_argument('--force', nargs='+', type=float, required=True)
    parser.add_argument('--seed-start', type=int, required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--benchmark', choices=tuple(BENCHMARKS), default='B0_nominal')
    parser.add_argument('--window', type=int, default=64)
    parser.add_argument('--matched-drift-mm', type=float, default=3.)
    args = parser.parse_args()
    if not (args.count > 0 and args.window >= 24 and all(4 <= t <= EPISODE-args.window
            for t in args.push_tick) and all(np.isfinite(f) and f > 0 for f in args.force)
            and np.isfinite(args.matched_drift_mm) and args.matched_drift_mm > 0):
        parser.error('Need positive sample count and force, full recovery windows, and a positive drift bound')
    for panel in (args.candidate, args.push_tick, args.force):
        if len(panel) != len(set(panel)):
            parser.error('Candidate, time and force panels must each contain unique values')
    seeds = list(range(args.seed_start, args.seed_start+args.count))
    keys = jax.vmap(jax.random.PRNGKey)(jp.asarray(seeds))
    env = fixed_env(args.task, args.model, 'pure', args.reference, args.benchmark, audit=True)
    references, axes, _ = candidate_references(env, args.reference)
    env.settings['push_force'] = 1.
    caps = np.repeat(CAPS, [1, 2, 2, 2])
    force_step, source = instrument(OrcaSuiteGrasp.step, (
        ('    t = state.info["step"] * self.dt\n', '    tick = state.info["step"]\n'),
        ('(t >= 10.) & (t < 10.2)', '(tick >= self.settings["probe_tick"]) & (tick < self.settings["probe_tick"]+4)'),
        ('super().step(', 'super(OrcaSuiteGrasp, self).step('),
    ))
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(task=args.task, benchmark=args.benchmark, candidates=args.candidate, seeds=seeds,
                    ticks=args.push_tick, force_n=args.force, control_dt=env.dt, pulse_ticks=4,
                    recovery_window=args.window, caps_rad=CAPS, matched_drift_mm=args.matched_drift_mm,
                    branch_fields=['matched_success', 'requested_peak_rad', 'impulse_ns', 'matched_departure_m',
                                   'clean_contact_recovered', 'final_offset_m'],
                    model_sha256=digest(args.model), reference_sha256=digest(args.reference),
                    force_source_sha256=source,
                    labeler_sha256=digest(Path(__file__).with_name('s19_cube_retarget.py')))
    (args.output/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    totals = dict(rows=0, eligible=0, open_loop=0, feedback_only=0, unrecovered=0, simulator_control_steps=0)
    with patch.object(OrcaSuiteGrasp, 'step', force_step), (args.output/'labels.jsonl').open('w') as stream:
        for tick in args.push_tick:
            env.settings['probe_tick'] = tick
            evaluate = labeler(env, strict_pad=args.task in PAD_TASKS, matched_drift_m=args.matched_drift_mm/1000,
                               push_tick=tick, recovery_end=tick+args.window, diagnostics=True)
            for candidate, force in product(args.candidate, args.force):
                nominal, ready, outcomes = jax.device_get(evaluate(references[candidate], axes, keys, force))
                np.testing.assert_allclose(outcomes[:, :, 2], force*4*env.dt, atol=2e-6, rtol=0)
                if not np.isfinite(outcomes).all():
                    raise FloatingPointError('Nonfinite branch outcomes')
                for seed, delivered, eligible, runs in zip(seeds, nominal, ready, outcomes):
                    passed = runs[:, 0].astype(bool)
                    successful = runs[passed]
                    minimum_cap = float(caps[passed].min()) if len(successful) else None
                    minimum_action = float(successful[:, 1].min()) if len(successful) else None
                    task_success = (runs[:, 4] > 0) & (runs[:, 5] <= .014)
                    task_cap = float(caps[task_success].min()) if task_success.any() else None
                    row = dict(seed=seed, candidate=candidate, tick=tick, force_n=force, nominal=bool(delivered),
                               ready=bool(eligible), survived_without_correction=bool(passed[0]),
                               minimum_tested_cap_rad=minimum_cap, minimum_requested_peak_rad=minimum_action,
                               minimum_task_cap_rad=task_cap,
                               branch_outcomes=runs.tolist())
                    stream.write(json.dumps(row)+'\n')
                    totals['rows'] += 1
                    totals['eligible'] += int(eligible)
                    totals['open_loop'] += int(passed[0])
                    totals['feedback_only'] += int(not passed[0] and passed.any())
                    totals['unrecovered'] += int(not passed.any())
                    totals['simulator_control_steps'] += EPISODE+len(caps)*args.window
                stream.flush()
                print(tick, candidate, force, sum(nominal), sum(ready), totals, flush=True)
            evaluate.clear_cache()
    (args.output/'complete.json').write_text(json.dumps(totals, indent=2)+'\n')


if __name__ == '__main__':
    main()
