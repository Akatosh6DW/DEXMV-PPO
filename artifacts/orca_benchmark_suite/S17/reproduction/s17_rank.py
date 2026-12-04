from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from s17_ball import BallGrasp, GraspPlan, OUT
from probe_s17_ball import replay, save_json
groups = defaultdict(list)
for i,line in enumerate(open(OUT/"development/diameter_screen.jsonl")):
    row = json.loads(line)
    for ep in row["replays"]:
        if ep["success"] and len(row["spec"][1])==4:
            n=sum(x>.02 for x in ep["final_clean_load_n"])
            groups[row["spec"][0]].append((n, ep["peak_force_n"], row["fit"]["fit_norm_m"], i, row, ep))
cases = [r for group in groups.values() for r in sorted(group, key=lambda r:(-r[0], r[1], r[2]))[:14]]
def evaluate(item):
    n, peak, fit, i, row, ep = item
    fields=row["plan"]
    plan = GraspPlan(**{k:np.array(v) if isinstance(v,list) else v for k,v in fields.items()})
    sim=BallGrasp(plan)
    evals=[replay(sim, seed, jitter=.002, push=push, preload=ep["preload"], precise=(seed==300))[0]
           for push in (0.,1.0) for seed in range(300,306)]
    rates=[np.mean([e["success"] for e in evals[j:j+6]]) for j in (0,6)]
    return dict(row=i, spec=row["spec"], plan=fields, fit=row["fit"], preload=ep["preload"],
                nominal=rates[0], push=rates[1], n_fingers=n,
                peak=max(e["peak_force_n"] for e in evals), episodes=evals)
if __name__=='__main__':
    with ProcessPoolExecutor(10) as pool:
        rows=list(pool.map(evaluate,cases))
    save_json(OUT/"development"/"diameter_robustness.json", rows)
    for d in sorted(groups):
        print(d)
        for r in sorted([r for r in rows if r["spec"][0]==d],
                        key=lambda r:(-r["nominal"],-r["push"],-r["n_fingers"],r["peak"]))[:3]:
            print({k:r[k] for k in ("row","spec","preload","nominal","push","n_fingers","peak")})
