"""S14 continuation with terminal bookkeeping preserved through autoreset."""

from pathlib import Path
import sys

import run_s14_job as job
from run_s09_transition_ppo import FIELDS, transition_wrap
from s13_runtime import digest, write_json


def main():
    output = Path(sys.argv[sys.argv.index("--output") + 1])
    original_train = job.runner.train.train

    def train(*args, **kwargs):
        kwargs["wrap_env_fn"] = transition_wrap
        write_json(output / "transition_config.json", dict(preserved_fields=FIELDS,
            physics_changed=False, reward_changed=False, eval_changed=False,
            source_sha256=digest(Path(__file__)),
            helper_sha256=digest(Path(__file__).with_name("run_s09_transition_ppo.py")),
            rationale="Keep time-limit truncation and episode logging at the autoreset boundary"))
        return original_train(*args, **kwargs)

    job.runner.train.train = train
    try:
        job.main()
    finally:
        job.runner.train.train = original_train


if __name__ == "__main__":
    main()
