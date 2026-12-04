"""Resume the four S03 counterfactual modes with bounded compiler caching."""

import gc
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from unittest.mock import patch
from zipfile import BadZipFile

import replay_s19_s03_tests as replay
from run_s19_guidance_history import digest, read


def progress_directory(output):
    return output.parent/'.control_modes'/output.name


def load_mode(path, binding):
    import numpy as np

    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as saved:
            if saved['configuration'].item() == binding:
                return saved['initial'], {key: saved[key] for key in saved.files
                                          if key not in ('configuration', 'initial')}
    except (BadZipFile, ValueError, KeyError):
        return None
    return None


def save_mode(path, binding, result):
    import numpy as np

    initial, trace = result
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix='.mode-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(stream, configuration=binding, initial=initial, **trace)
            stream.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def resume_modes(factory):
    import jax

    def evaluator(env, net, seeds, *, replay=False):
        job_path = Path(sys.argv[sys.argv.index('--job')+1])
        job = read(job_path)
        if not job.get('paired_replay'):
            raise ValueError('S03 mode resumption requires the registered counterfactual replay')
        output = Path(job['output'])
        binding = digest(output/'run_config.json')
        context = 'pushed' if env.settings['push_force'] else 'nominal'
        mode = 'replay' if replay else 'closed'
        path = progress_directory(output)/f'{context}_{mode}.npz'

        def evaluate(*inputs):
            result = load_mode(path, binding)
            if result is None:
                compiled = factory(env, net, seeds, replay=replay)
                result = jax.device_get(compiled(*inputs))
                jax.clear_caches()
                gc.collect()
                save_mode(path, binding, result)
            return result

        return evaluate

    return evaluator


def main():
    original = replay.replay_evaluator
    committed = replay.complete

    def control_evaluator(model, reference, *, reuse_compilation=False, reuse_audit_loads=False):
        if reuse_compilation or reuse_audit_loads:
            raise ValueError('S03 counterfactual replay requires independent evaluators per mode')
        evaluate = original(model, reference)
        scope = evaluate.__globals__
        scope['evaluator'] = resume_modes(scope['evaluator'])
        return evaluate

    def complete(directory, job_path, first, count, paired):
        saved = committed(directory, job_path, first, count, paired)
        if saved and paired and '--audit-only' not in sys.argv:
            path = progress_directory(directory)
            if path.is_dir():
                shutil.rmtree(path)
        return saved

    with patch.object(replay, 'replay_evaluator', control_evaluator), patch.object(replay, 'complete', complete):
        replay.main()


if __name__ == '__main__':
    main()
