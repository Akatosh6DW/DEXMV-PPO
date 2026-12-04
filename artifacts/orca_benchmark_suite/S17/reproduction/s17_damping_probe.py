from dataclasses import replace
from itertools import product
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from probe_s17_ball import load_plan, replay, save_json
from s17_ball import BallGrasp, OUT
def task(spec):
    young, dt, damping, opening = spec
    plan=load_plan(OUT/'inputs/grasp_plan.json')
    base=BallGrasp(plan)
    if opening!=1.:
        plan=replace(plan,ctrl_open=np.clip(plan.ctrl_touch+opening*(plan.ctrl_open-plan.ctrl_touch),base.low,base.high))
    sim=BallGrasp(plan,young=young,timestep=dt,damping=damping)
    try:
        ep,ts=replay(sim,5100,jitter=.002,preload=.5,trace=True)
    except (FloatingPointError, RuntimeError) as error:
        return dict(spec=spec, duration=float(sim.data.time), lifted=False, peak_strain=float("inf"), min_volume_ratio=0., success=False, terminal_hold_sec=0., post_release_forbidden_force_n=0., error=str(error))
    return dict(spec=spec, duration=ts["time"][-1], **ep)
if __name__=='__main__':
    cases=list(product((1e4,2e4,4e4,8e4),(.0005,.001),(.000125,.00025), (1.,1.5)))
    with ProcessPoolExecutor(12) as pool:
        rows=[]
        for ep in pool.map(task,cases):
            print(ep['spec'],ep['duration'],ep['lifted'],round(ep['peak_strain'],4),round(ep['min_volume_ratio'],4),ep['success'],round(ep['terminal_hold_sec'],3),round(ep['post_release_forbidden_force_n'],3),flush=True)
            rows.append(ep)
        save_json(OUT/'development'/'soft_damping_opening.json', rows)
