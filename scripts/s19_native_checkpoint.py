"""Read frozen experiment checkpoints as host arrays for native policy evaluation."""

import pickle


class IgnoredTrainingState:
    pass


def host_array(factory, args, state, _abstract_state):
    array = factory(*args)
    array.__setstate__(state)
    return array


class HostCheckpoint(pickle.Unpickler):
    training_types = {
        ('brax.training.acme.running_statistics', 'RunningStatisticsState'): IgnoredTrainingState,
        ('brax.training.acme.running_statistics', 'NormalizationMode'): int,
        ('brax.training.types', 'UInt64'): IgnoredTrainingState,
        ('jax._src.array', '_reconstruct_array'): host_array,
    }

    def find_class(self, module, name):
        key = module, name
        if key in self.training_types:
            return self.training_types[key]
        if ((module == 'numpy' and name in ('ndarray', 'dtype'))
                or (module in ('numpy.core.multiarray', 'numpy._core.multiarray') and name == '_reconstruct')):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'Unsupported native checkpoint entry {module}.{name}')


def load_host_actor(path):
    with path.open('rb') as stream:
        return HostCheckpoint(stream).load()[1]
