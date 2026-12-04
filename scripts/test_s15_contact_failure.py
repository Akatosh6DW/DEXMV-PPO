import unittest
import jax
import jax.numpy as jp
import numpy as np
from flax import struct
from run_s15_contact_failure import ContactFailureTraining, finish_bad_contact
from s15_controllers import make_env, runner


@struct.dataclass
class Sample:
    done: object
    reward: object
    metrics: object


class FailureTests(unittest.TestCase):
    def sample(self, released=1., forbidden=1., depth=0., done=0.):
        return Sample(jp.float32(done), jp.float32(1), dict(released=jp.float32(released),
            substep_forbidden=jp.float32(forbidden), substep_penetration=jp.float32(depth)))

    def test_release_boundary_and_no_double_penalty(self):
        self.assertEqual(float(finish_bad_contact(self.sample(released=0),.05).reward),1.)
        result = finish_bad_contact(self.sample(),.05)
        self.assertEqual(float(result.done),1.)
        self.assertEqual(float(result.reward),-1.5)
        self.assertEqual(float(finish_bad_contact(self.sample(done=1),.05).reward),1.)
        self.assertEqual(float(finish_bad_contact(self.sample(forbidden=0,depth=.004),.05).done),1.)
        self.assertEqual(float(finish_bad_contact(self.sample(forbidden=0),.05).done),0.)

    def test_native_physics_unchanged_until_failure(self):
        inp = runner.ROOT/"artifacts/orca_benchmark_suite/S14/contact_v2_inputs"
        def env():
            return make_env("S07",inp/"model.xml","pure",inp/"reference.npz")
        plain, training = env(),ContactFailureTraining(env())
        states = [e.reset(jax.random.PRNGKey(164004)) for e in (plain,training)]
        action = plain.ctrl_to_action(jp.asarray(plain._config.initial_ctrl))
        steps = [jax.jit(e.step) for e in (plain,training)]
        found = False
        for _ in range(90):
            states = [f(s,action) for f,s in zip(steps,states)]
            np.testing.assert_array_equal(states[0].data.integration_words,states[1].data.integration_words)
            if states[1].metrics["quality_terminated"]:
                self.assertEqual(float(states[0].done),0.)
                self.assertEqual(float(states[1].done),1.)
                found = True
                break
        self.assertTrue(found)


if __name__ == "__main__":
    unittest.main()
