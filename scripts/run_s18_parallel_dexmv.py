"""Run the locked S18 DexMV evaluator with four native physics processes."""

from contextlib import ExitStack

import s18_dexmv_transfer as transfer
from s15_parallel_native import partition_native


if __name__ == "__main__":
    serial_evaluator = transfer.evaluator
    with ExitStack() as resources:
        def evaluator(env, frozen, keys):
            resources.enter_context(partition_native(env.native, 4))
            return serial_evaluator(env, frozen, keys)

        transfer.evaluator = evaluator
        transfer.main()
