"""Factories and scoring for the historical fixed-base Orca tasks."""

from hashlib import sha256
import json
import pickle

# Adds the in-tree MuJoCo Playground to the import path.
from run_orca_suite_job import evaluator as broad_evaluator, summarize as broad_scores

from brax.training.agents.ppo import networks
import jax
import jax.numpy as jp
import numpy as np

from orca_cylinder_s02_env import OrcaCylinderS02Grasp
from orca_raw_can_env import OrcaRawCanGrasp
from orca_residual_env import OrcaResidualGrasp
from orca_s03_env import OrcaS03Grasp
from orca_s05_env import OrcaS05Grasp
from orca_s06_env import OrcaS06Grasp
from orca_s07_env import OrcaS07Grasp
from orca_s08_env import OrcaS08Grasp
from orca_shape_pilot_env import OrcaShapePilot
from prepare_hic_orca_object import digest
from run_s05_job import evaluator as pad_evaluator, summarize as pad_scores
from run_s08_job import evaluator as wrap_evaluator, summarize as wrap_scores


SHAPE_TASKS = {'cylinder_transfer': 'cylinder', 'cuboid_pilot': 'cuboid'}
class EarlyCubeRecoveryLabels(OrcaResidualGrasp):
    """The historical 36 mm task with external force used only to collect labels."""

    def __init__(self, model, arm, reference):
        super().__init__(model, arm, reference, .08)
        self.settings = {'push_force': .15}

    def reset(self, key):
        state = super().reset(key)
        angle = jax.random.uniform(jax.random.fold_in(key, 5529), (), maxval=2*jp.pi)
        direction = jp.array([jp.cos(angle), jp.sin(angle), 0.])
        return state.replace(info=dict(state.info, push_direction=direction, applied_push=jp.zeros(3)))

    def step(self, state, action):
        tick = state.info['step']
        pushing = (tick >= 200) & (tick < 204)
        force = jp.where(pushing, self.settings['push_force']*state.info['push_direction'], 0.)
        applied = jp.r_[force, jp.zeros(3)]
        data = state.data.replace(xfrc_applied=state.data.xfrc_applied.at[self._cube_body_id].set(applied))
        nxt = super().step(state.replace(data=data), action)
        return nxt.replace(info=dict(nxt.info, applied_push=force))


TASKS = {'cube': OrcaS03Grasp, 'early_cube': EarlyCubeRecoveryLabels,
         'cylinder_s02': OrcaCylinderS02Grasp, 'cylinder_raw': OrcaRawCanGrasp,
         'S05': OrcaS05Grasp, 'S06': OrcaS06Grasp, 'S07': OrcaS07Grasp, 'S08': OrcaS08Grasp}
TASKS.update(dict.fromkeys(SHAPE_TASKS, OrcaShapePilot))
PAD_TASKS = frozenset(('S05', 'S06', 'S07', 'S08'))
NUMERICAL_TASKS = frozenset(('cylinder_s02', 'cylinder_raw', *SHAPE_TASKS))


def recorded_cylinder(environment, evidence_directory):
    from cylinder_s02_numerical_failure import FailurePhysics
    from cylinder_s02_terminal_tail import TerminalCylinderGrasp

    class RecordedCylinderGrasp(environment):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.native = FailurePhysics(self.mj_model, np.asarray(self.sensor_membership),
                                         self.contact_cone, self.n_substeps, self._forbidden_gids,
                                         True, evidence_dir=evidence_directory)

        _step_physics = TerminalCylinderGrasp._step_physics

        def step(self, state, action):
            nxt = super().step(state, action)
            invalid = state.data.physics_invalid | nxt.data.physics_invalid
            active = state.data.episode_active & (nxt.done == 0) & ~invalid
            return nxt.replace(done=jp.where(invalid, jp.float32(1), nxt.done),
                               data=nxt.data.replace(physics_invalid=invalid, episode_active=active))

    return RecordedCylinderGrasp


def fixed_env(task, model, arm, reference, benchmark, *, audit=False, shaping=1.,
              pad_shaping=2., height_weight=0., variant='video', raw_reference=None,
              numerical_evidence=None):
    environment = TASKS[task]
    if task == 'early_cube':
        if benchmark != 'B0_nominal':
            raise ValueError('Early cube recovery labels use the historical nominal reset')
        return environment(model, arm, reference)
    if numerical_evidence is not None:
        if task not in NUMERICAL_TASKS or not audit:
            raise ValueError('Numerical recovery is reserved for audited cylinder evaluations')
        environment = recorded_cylinder(environment, numerical_evidence)
    if task in PAD_TASKS:
        return environment(model, arm, reference, benchmark=benchmark,
                           pad_shaping=pad_shaping, height_weight=height_weight)
    if task == 'cylinder_raw':
        if variant != 'video' or shaping != 1.:
            raise ValueError('The raw RGB recipe uses its original rewards and reference interface')
        return environment(model, arm, reference, benchmark=benchmark, audit=audit)
    kwargs = dict(benchmark=benchmark, audit=audit, variant=variant, raw_reference=raw_reference)
    if task in SHAPE_TASKS:
        kwargs.update(shape=SHAPE_TASKS[task], shaping=shaping, height_weight=height_weight)
    if task == 'cube':
        kwargs['shaping'] = shaping
    return environment(model, arm, reference, **kwargs)


def physics_model_digest(task, env, source):
    if task in SHAPE_TASKS:
        return sha256((env.evaluation_xml+'\n').encode()).hexdigest()
    return digest(source)


def fixed_evaluator(task, env, net, seeds):
    if task == 'S08':
        if env.benchmark != 'B5_push':
            return wrap_evaluator(env, net, seeds)
        from s19_ppo_resume import instrument

        force_evaluator, _ = instrument(wrap_evaluator, (
            ('                    initial_penetration=nxt.info["initial_penetration"],\n',
             '                    initial_penetration=nxt.info["initial_penetration"],\n'
             '                    applied_force=jp.where(alive,nxt.info["applied_push"],jp.zeros(3)),\n'),
        ))
        return force_evaluator(env, net, seeds)
    if getattr(env, 'base_policy', None) is not None and task not in PAD_TASKS:
        return composite_evaluator(env, net, seeds)
    if task in ('cylinder_raw', 'cylinder_transfer'):
        from orca_cylinder_evaluation import evaluator as raw_evaluator

        return raw_evaluator(env, net, seeds)
    factory = pad_evaluator if task in PAD_TASKS else broad_evaluator
    return factory(env, net, seeds)


def fixed_scores(task, trace, env, seeds):
    if task in PAD_TASKS:
        summarize = wrap_scores if task == 'S08' else pad_scores
        row, episodes = summarize(trace, seeds)
        return dict(row, clean_success30=row['success30']), episodes
    row, episodes = broad_scores(trace, env, seeds)
    if task in ('cylinder_raw', 'cylinder_transfer'):
        for index, episode in enumerate(episodes):
            episode['whole_episode_clean_success30'] = bool(
                episode['clean_success30'] and episode['max_penetration_m'] <= .003)
            episode['drop'] = bool(not trace['alive'][index, -1])
        row['whole_episode_clean_success30'] = sum(e['whole_episode_clean_success30'] for e in episodes)/len(episodes)
    return row, episodes


def disturbance_parent(checkpoint, model, reference, method, task):
    config = json.loads((checkpoint.parent.parent / 'run_config.json').read_text())
    required = dict(method=method, model_sha256=digest(model), reference_sha256=digest(reference))
    if (config.get('task', 'cube') != task or config.get('base_checkpoint')
            or any(config.get(key) != value for key, value in required.items())):
        raise ValueError('Disturbance adaptation requires a matched standalone training checkpoint')
    return pickle.loads(checkpoint.read_bytes())


def composite_evaluator(env, net, seeds):
    """Score applied actions and retain proposals as separate audit channels."""
    infer = networks.make_inference_fn(net)
    scale = env.residual_bound if env.arm == 'residual' else (env._uppers-env._lowers)/2
    keys = jax.vmap(jax.random.PRNGKey)(jp.asarray(seeds, jp.int32))

    @jax.jit
    def evaluate(params):
        policy = infer(params, deterministic=True)

        def episode(key):
            initial = env.reset(key)

            def step(carry, _):
                state, alive = carry
                proposal = policy(state.obs, key)[0]
                nxt = env.step(state, proposal)
                live = alive & (nxt.done == 0)
                m, info = nxt.metrics, nxt.info
                actual = jp.clip(info['base_action']+info['correction_requested']/scale, -1., 1.)
                trace = dict(action=actual, policy_action=proposal, active=alive, alive=live,
                             hold=jp.where(live, m['hold_sec'], 0.), reward=jp.where(alive, nxt.reward, 0.),
                             ctrl=nxt.data.ctrl, forbidden=m['forbidden_contact'], contacts=m['contact_count'],
                             thumb=m['thumb_contact'], released=m['released'], cube_z=m['cube_z'],
                             spawn_z=info['cube_spawn_pos'][2], finger_normal_force=info['finger_normal_force'],
                             requested_residual=info['requested_residual'], effective_residual=info['effective_residual'],
                             desired_ctrl=info['desired_ctrl'], video_base=info['video_base'], push=info['applied_push'],
                             substep_penetration=m['substep_penetration'], substep_forbidden=m['substep_forbidden'],
                             substep_force_peak=m['substep_force_peak'], correction_realized=info['correction_realized'],
                             correction_requested=info['correction_requested'], motion_latch=info['motion_latch'])
                return (nxt, live), trace

            trace = jax.lax.scan(step, (initial, jp.bool_(True)), None, length=800)[1]
            return initial.data.qpos, trace

        return jax.vmap(episode)(keys)

    return evaluate
