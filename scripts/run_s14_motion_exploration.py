"""Scale only the new latched branch's training exploration distribution.

Deterministic controller outputs and initial parameter tensors are unchanged.
The frozen base retains its original inference function. Action limits remain
inside the controller, so a wider distribution does not enlarge the 0.08 rad cap.
"""

import argparse
import math
from pathlib import Path
import sys

from brax.training import distribution

import run_s14_latched_motion as training
from run_s14_job import runner
from s13_runtime import digest, write_json


def scale_factory(factory, factor):
    if not math.isfinite(factor) or not 1 <= factor <= 3:
        raise ValueError("Exploration multiplier must be finite and in [1,3]")

    def make(*args, **kwargs):
        net = factory(*args, **kwargs)
        old = net.parametric_action_distribution
        if (type(old) is not distribution.NormalTanhDistribution or old.param_size != 34
                or old._min_std != .001 or old._var_scale != 1):
            raise ValueError("Expected the unmodified 17-action Brax tanh-normal distribution")
        return net.replace(parametric_action_distribution=distribution.NormalTanhDistribution(
            event_size=17, min_std=.001, var_scale=factor))

    return make


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--correction-exploration-multiplier", type=float, required=True)
    args, rest = parser.parse_known_args()
    factor = args.correction_exploration_multiplier
    if not math.isfinite(factor) or not 1 <= factor <= 3:
        parser.error("Exploration multiplier must be finite and in [1,3]")
    output = Path(rest[rest.index("--output")+1])
    original_train = runner.train.train

    def train(*values, **kwargs):
        kwargs["network_factory"] = scale_factory(kwargs["network_factory"], factor)
        write_json(output/"correction_exploration_config.json", dict(
            pre_tanh_std_multiplier=factor,
            scale_formula="factor * (softplus(raw_scale) + 0.001)",
            only_new_branch_stochastic_training=True, frozen_base_changed=False,
            mean_parameters_changed=False, critic_changed=False, reward_changed=False,
            ordinary_on_policy_ppo_loss=True, sampling_and_likelihood_same_distribution=True,
            stochastic_deployment_requires_this_distribution=True,
            deterministic_deployment_changed=False, total_residual_bound_rad=.08,
            physical_noise_note="Small-action approximation: 0.08*latch*std, before tanh and total clipping",
            source_sha256=digest(Path(__file__)), brax_distribution_sha256=digest(Path(distribution.__file__))))
        return original_train(*values, **kwargs)

    runner.train.train = train
    sys.argv = [sys.argv[0], *rest]
    try:
        training.main()
    finally:
        runner.train.train = original_train


if __name__ == "__main__":
    main()
