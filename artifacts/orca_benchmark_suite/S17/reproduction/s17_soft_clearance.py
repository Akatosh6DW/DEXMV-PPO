from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product
import numpy as np
from scipy.spatial.transform import Rotation
from probe_s17_ball import load_plan, replay, save_json
from s17_ball import BallGrasp, OUT

PLAN = OUT/'inputs/grasp_plan.json'

def trial(case):
    height_mm, seed, push = case
    p=load_plan(PLAN)
    r=Rotation.from_euler('x',p.rotation_deg,degrees=True)
    p=replace(p,relative_center=p.relative_center-r.inv().apply([0,0,height_mm/1000]))
    sim=BallGrasp(p,young=10000.,timestep=.001,damping=.00025)
    row,_=replay(sim,seed,jitter=.002,preload=.5,push=push)
    return dict(height_mm=height_mm,plan=asdict(p),**row)

if __name__=='__main__':
    cases=list(product((0,2,4,6,-2),range(5310,5316),(0.,.8)))
    rows=[]
    with ProcessPoolExecutor(5) as pool:
        for row in pool.map(trial,cases,chunksize=1):
            print(row['height_mm'],row['seed'],row['push_n'],row['success'],
                  round(row['peak_strain'],3),row['simulated_sec'],flush=True)
            rows.append(row)
    save_json(OUT/'development'/'soft_wrist_height.json',rows)
