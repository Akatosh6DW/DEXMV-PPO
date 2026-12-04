"""Isolated E0 cost microbenchmark; updated parameters are never published.

Use Brax's actual PPO objective and action distribution on fresh on-policy data.
This small sequential collector is not a full-production throughput benchmark.
"""

import time

from brax.training import types
from brax.training.agents.ppo import losses, networks
import jax
import jax.numpy as jp
import numpy as np
import optax

from s13_runtime import OUT,ROOT,Runtime,write_json,write_csv,digest
from train_orca_matched import initialize_matched


def main():
    folder=OUT/"E0_update_timing";folder.mkdir(parents=True,exist_ok=False)
    jax.config.update("jax_default_matmul_precision","highest")
    jax.config.update("jax_pmap_shmap_merge",False)
    rt=Runtime("S08")
    net,_=initialize_matched(rt.env,rt.seed,.1)
    norm=rt.params[0]
    params=losses.PPONetworkParams(policy=rt.params[1],value=rt.params[2])
    original=params;optimizer=optax.adam(1e-4);optstate=optimizer.init(params)
    inference=networks.make_inference_fn(net)
    sample=jax.jit(lambda params,obs,key:inference((norm,params.policy,params.value))(obs,key))

    @jax.jit
    def update(params,optstate,data,key):
        def objective(p):
            return losses.compute_ppo_loss(p,norm,data,key,net,
                entropy_cost=.0001,discounting=.99,clipping_epsilon=.3)
        (value,metrics),grads=jax.value_and_grad(objective,has_aux=True)(params)
        changes,optstate=optimizer.update(grads,optstate,params)
        return optax.apply_updates(params,changes),optstate,metrics

    costs=[dict(stage="environment_first_compile",control_steps=0,physics_substeps=0,
        ppo_updates=0,wall_time_s=rt.compile_sec)]
    state=rt.reset(136000);key=jax.random.PRNGKey(136500)
    start=time.perf_counter();sample.lower(params,state.obs,key).compile()
    costs.append(dict(stage="sampler_first_compile",control_steps=0,physics_substeps=0,
        ppo_updates=0,wall_time_s=time.perf_counter()-start))
    records=[]
    for cycle in range(2):
        start=time.perf_counter();before=rt.count;batch=[]
        for b in range(4):
            state=rt.reset(136000+cycle*100+b);trajectory=[]
            for k in range(20):
                key,subkey=jax.random.split(key)
                action,extras=sample(params,state.obs,subkey)
                nxt=rt.step(state,action)
                trajectory.append(types.Transition(observation=state.obs,action=action,
                    reward=nxt.reward,discount=1-nxt.done,next_observation=nxt.obs,
                    extras=dict(policy_extras=extras,state_extras=dict(truncation=jp.float32(0)))))
                state=rt.reset(136800+cycle*100+b*20+k) if bool(nxt.done) else nxt
            batch.append(jax.tree_util.tree_map(lambda *x:jp.stack(x),*trajectory))
        data=jax.tree_util.tree_map(lambda *x:jp.stack(x),*batch)
        jax.block_until_ready(data)
        costs.append(dict(stage="online_collection_microbatch",cycle=cycle,
            control_steps=rt.count-before,physics_substeps=(rt.count-before)*10,
            ppo_updates=0,wall_time_s=time.perf_counter()-start))
        if cycle==0:
            start=time.perf_counter();update.lower(params,optstate,data,key).compile()
            costs.append(dict(stage="ppo_update_first_compile",control_steps=0,physics_substeps=0,
                ppo_updates=0,wall_time_s=time.perf_counter()-start))
        for epoch in range(4):
            key,subkey=jax.random.split(key);start=time.perf_counter()
            params,optstate,metrics=update(params,optstate,data,subkey)
            jax.block_until_ready((params,optstate,metrics))
            elapsed=time.perf_counter()-start
            costs.append(dict(stage="ppo_update",cycle=cycle,epoch=epoch,control_steps=0,
                physics_substeps=0,ppo_updates=1,wall_time_s=elapsed))
            records.append(dict(cycle=cycle,epoch=epoch,online_control_steps=rt.count,
                **{k:float(v) for k,v in metrics.items()}))
    delta={}
    for name in ("policy","value"):
        old,new=map(jax.tree_util.tree_leaves,(getattr(original,name),getattr(params,name)))
        delta[name]=float(np.sqrt(sum(np.sum((np.asarray(x)-np.asarray(y))**2) for x,y in zip(new,old))))
        assert delta[name]>0 and all(np.isfinite(np.asarray(x)).all() for x in new)
    assert digest(rt.checkpoint)==rt.identity["checkpoint_sha256"]
    write_csv(folder/"throughput.csv",costs);write_csv(folder/"update_metrics.csv",records)
    write_json(folder/"summary.json",dict(status="passed",task="S08",purpose="E0 isolated timing, not E3",
        control_steps=rt.count,physics_substeps=rt.count*10,ppo_updates=8,
        cycles=2,sequential_envs_per_batch=4,unroll_length=20,updates_per_batch=4,
        observations="frozen normalization, unchanged actor/critic channels",
        changed_parameter_l2=delta,checkpoint_sha256=rt.identity["checkpoint_sha256"],
        parameters_discarded=True,production_policy_unchanged=True,
        seed_range=[136000,136999],source_sha256=digest(ROOT/"scripts/time_s13_ppo_update.py"),
        limitation="Microbatch arithmetic/collection timing only; not 32-env production throughput or policy improvement."))
    print(dict(control_steps=rt.count,ppo_updates=8,parameter_delta=delta),flush=True)


if __name__=="__main__":main()
