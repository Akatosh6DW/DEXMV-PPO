"""Ablate critic initialization only; keep the fresh zero-mean actor unchanged."""

import copy
import json
from pathlib import Path
import sys

import run_s15_job as job
from s15_controllers import load_parent
from s13_runtime import digest, write_json


def inherit_critic(initial, parent):
    return (initial[0],initial[1],copy.deepcopy(parent[2]))


def main():
    def value(flag):
        return sys.argv[sys.argv.index(flag)+1]
    if value("--stage") != "adapt":
        raise ValueError("Critic initialization ablation applies only to a new correction network")
    output=Path(value("--output"))
    checkpoint=Path(value("--base-checkpoint"))
    parent,_=load_parent(checkpoint,Path(value("--input")),value("--method"))
    original_init,original_train=job.INITIALIZE,job.runner.train.train

    def initialize(*values,**kwargs):
        net,params=original_init(*values,**kwargs)
        return net,inherit_critic(params,parent)

    def train(*values,**kwargs):
        metadata=dict(critic="copied from the frozen standalone parent",
            parent_checkpoint=str(checkpoint),parent_sha256=digest(checkpoint),
            actor_features="fresh common seed, unchanged from S15 original adaptation",
            actor_mean="zero initialized",actor_exploration="unchanged",
            parent_actor_frozen=True,reward_changed=False,physics_changed=False,
            prior_critic_cost="included in parent base training; no extra warmup",
            source_sha256=digest(Path(__file__)))
        write_json(output/"critic_initialization_config.json",metadata)
        for name in ("run_config.json","s15_config.json"):
            path=output/name
            cfg=json.loads(path.read_text())
            cfg["critic_initialization_variant"]=metadata
            write_json(path,cfg)
        return original_train(*values,**kwargs)

    job.INITIALIZE,job.runner.train.train=initialize,train
    try:
        job.main()
    finally:
        job.INITIALIZE,job.runner.train.train=original_init,original_train


if __name__ == "__main__":
    main()
