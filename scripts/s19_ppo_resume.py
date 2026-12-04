"""Persist the full CPU Brax PPO state at the end of each training epoch."""

from hashlib import sha256
import inspect
import pickle
from textwrap import dedent

from brax.training.agents.ppo import train as brax
import jax


def atomically_pickle(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        pickle.dump(value, stream, protocol=5)
    temporary.replace(path)


def instrument(function, seams, **extra):
    source = dedent(inspect.getsource(function))
    digest = sha256(source.encode()).hexdigest()
    for old, new in seams:
        if source.count(old) != 1:
            raise RuntimeError(f'{function.__name__} does not match its resumable checkpoint hooks')
        source = source.replace(old, new)
    scope = dict(function.__globals__, **extra)
    exec(compile(source, inspect.getsourcefile(function), 'exec'), scope)
    return scope[function.__name__], digest


def implementation():
    """Add two checkpoint hooks without changing the installed Brax optimizer."""
    seams = (
        ('    run_evals: bool = True,\n',
         '    run_evals: bool = True,\n    s19_restore=None,\n    s19_commit=None,\n'),
        ('  current_step = 0\n',
         '  current_step = 0\n  first_epoch = 0\n'
         '  if s19_restore is not None:\n'
         '    first_epoch, current_step, arrays = s19_restore\n'
         '    training_state, env_state, local_key, key_envs = jax.device_put(arrays)\n'),
        ('  for it in range(num_evals_after_init):\n',
         '  for it in range(first_epoch, num_evals_after_init):\n'),
        ('    policy_params_fn(current_step, make_policy, params)\n',
         '    if s19_commit is not None:\n'
         '      s19_commit(it + 1, current_step, (training_state, env_state, local_key, key_envs))\n'
         '    policy_params_fn(current_step, make_policy, params)\n'),
    )
    return instrument(brax.train, seams)


class EpochStore:
    def __init__(self, path, recipe):
        self.path, self.recipe = path, recipe

    def save(self, epoch, step, arrays):
        atomically_pickle(self.path, dict(recipe=self.recipe, devices=len(jax.local_devices()),
                                          backend=jax.default_backend(),
                                          state=(epoch, step, jax.device_get(arrays))))

    def load(self):
        with self.path.open('rb') as stream:
            payload = pickle.load(stream)
        if (payload['recipe'] != self.recipe or payload['devices'] != len(jax.local_devices())
                or payload.get('backend', 'cpu') != jax.default_backend()):
            raise ValueError('PPO resume state does not match this recipe, backend or device count')
        return payload['state']
