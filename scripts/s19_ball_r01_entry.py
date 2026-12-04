"""Apply the frozen R1 closure reference to the two original R01 actor families."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from run_s19_guidance_history import digest, read, save
from s17_ball import DT, END_SEC, PHASE_OBS_COLUMN
from s17_formal_control import MATERIAL
from s19_ball_worker import make_sim
from train_s17_soft_repair import PLAN
import train_s17_soft_repair as phase
import train_s17_soft_geometric as geometry


FIT_ENV = 'S19_R01_GEOMETRIC_FIT'


def mapped_sim(fit):
    data = read(fit)
    context = 'soft_s17'
    chosen = data['methods']['recovery']
    mapping = chosen['mapping'][context]
    if (data['version'] != 'S19-ball-map-1' or data['source_sha256'] != digest(PLAN)
            or mapping[0] != 0. or mapping[3] != 0.):
        raise ValueError('This R01 pairing requires the frozen synchronous closure and wrist timing')
    sim = make_sim(phase.load_plan(PLAN), phase.condition_args('soft', 'nominal'), mapping)
    sim.reset(0, preload=MATERIAL['soft']['preload'])
    return sim


def remapped_clone(path, sim):
    """Relabel the same teacher phases using the R1 reference and original limits."""
    with np.load(path, allow_pickle=False) as data:
        samples = data['obs'][..., PHASE_OBS_COLUMN].ravel().astype(np.float64)
    times, index = np.unique(samples*END_SEC+DT, return_inverse=True)
    target = np.asarray([sim.normalize(sim.reference(time)) for time in times])[index]
    basis = phase.phase_basis(samples)
    weights, _, rank, _ = np.linalg.lstsq(basis, target, rcond=None)
    if rank != 2:
        raise ValueError('R01 samples do not identify both closure phases')
    error = float(np.max(np.abs(basis @ weights - target)))
    return weights.astype(np.float32), error


def closure_endpoints(sim):
    center = sim.reference(END_SEC).copy()

    def endpoints(chart, action):
        _, directions, low, high = chart
        return np.clip(center + np.clip(action, -2.5, 2.5) @ directions, low, high)

    return endpoints


def main():
    if len(sys.argv) == 1:
        sim = mapped_sim(Path(os.environ[FIT_ENV]))
        with patch.object(geometry, 'endpoints', closure_endpoints(sim)):
            geometry.training_worker()
        return
    parser = ArgumentParser(add_help=False)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--family', choices=('phase', 'geometry'), required=True)
    args, command = parser.parse_known_args()
    sim = mapped_sim(args.fit)
    output = Path(command[command.index('--output')+1])
    if args.family == 'phase':
        with (
            patch.object(phase, 'clone', lambda path: remapped_clone(path, sim)),
            patch.object(sys, 'argv', [sys.argv[0], *command]),
        ):
            phase.main()
    else:
        env = {FIT_ENV: str(args.fit.resolve())}
        with (
            patch.dict(os.environ, env),
            patch.object(geometry, 'endpoints', closure_endpoints(sim)),
            patch.object(geometry, '__file__', __file__),
            patch.object(sys, 'argv', [sys.argv[0], *command]),
        ):
            geometry.main()
    save(output/'s19_reference.json', dict(fit_sha256=digest(args.fit), family=args.family,
                                           close=sim.reference(END_SEC).tolist()))


if __name__ == '__main__':
    main()
