"""Train a causal shared recovery policy over pooled references with clipped PPO."""

from argparse import ArgumentParser
import csv
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from probe_s17_ball import save_json
from s12_physics_pool import PhysicsPool
from s18_physics import ACTION_DIM, CAPS, CANDIDATES, OBS_DIM, TRAIN, VALID, network_action


class PPO(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(OBS_DIM, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(),
                                   nn.Linear(32, ACTION_DIM))
        self.critic = nn.Sequential(nn.Linear(OBS_DIM, 48), nn.Tanh(), nn.Linear(48, 1))
        self.log_std = nn.Parameter(torch.full((ACTION_DIM,), -2.15))
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)

    def distribution(self, obs):
        return Normal(self.actor(obs), self.log_std.clamp(-3.7, -.75).exp())

    def export(self):
        return [(module.weight.detach().numpy().copy(), module.bias.detach().numpy().copy())
                for module in self.actor if isinstance(module, nn.Linear)]


def tensor(obs):
    return torch.as_tensor(np.asarray(obs), dtype=torch.float32)


def train(args, pool):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = PPO()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    width = args.workers
    names = [None] * width
    obs = np.zeros((width, OBS_DIM), np.float32)

    def restart(done):
        jobs = []
        for slot, reset in enumerate(done):
            if reset:
                name = str(rng.choice(TRAIN))
                names[slot] = name
                jobs.append((slot, name, int(rng.integers(len(CANDIDATES))),
                             int(rng.integers(201000, 500000)), float(rng.choice(CAPS))))
            else:
                jobs.append(None)
        for slot, value in enumerate(pool.map("reset", jobs)):
            if value is not None:
                obs[slot] = value

    rows = []
    ended = []
    prefix_cost = 0
    val_seed = tuple(range(511000, 511000 + args.validation_starts))
    restart(np.ones(width, bool))
    prefix_cost += width

    def checkpoint(step):
        weights = model.export()
        samples = np.random.default_rng(12).normal(size=(4, OBS_DIM)).astype(np.float32)
        with torch.no_grad():
            expected = torch.tanh(model.actor(tensor(samples))).numpy()
        np.testing.assert_allclose(np.array([network_action(weights, row) for row in samples]), expected,
                                   atol=5e-7, rtol=1e-6)
        payload = {f"{label}{i}": value for i, layer in enumerate(weights)
                   for label, value in zip(("w", "b"), layer, strict=True)}
        np.savez_compressed(args.output/f"policy_{step:06d}.npz", **payload)
        jobs = [(name, 0, seed, (.04,), weights) for name, seed in product(VALID, val_seed)]
        rollouts = [row for batch in pool.map("eval", jobs) for row in batch]
        save_json(args.output/f"validation_{step:06d}.json", rollouts)
        row = dict(step=step, training_resets=prefix_cost, train_episodes=len(ended),
                   train_recovery=sum(x["sustained"] for x in ended),
                   val_nominal=sum(x["delivery"] for x in rollouts if not x["pushed"]),
                   val_recovery=sum(x["sustained"] for x in rollouts if x["pushed"]),
                   val_count=len(jobs), val_quality=sum(x["full_quality"] for x in rollouts if x["pushed"]),
                   max_residual_rad=max(x["max_residual_rad"] for x in rollouts),
                   max_strain=max(max(x["phase_strain"]) for x in rollouts))
        rows.append(row)
        with (args.output/"metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(rows)
        print(row, flush=True)

    checkpoint(0)
    for run in range(1, args.rounds + 1):
        rollout = []
        for _ in range(args.horizon):
            state = tensor(obs.copy())
            with torch.no_grad():
                dist = model.distribution(state)
                sample = dist.sample()
                action = torch.tanh(sample).numpy()
                lp = dist.log_prob(sample).sum(dim=-1)
                value = model.critic(state).squeeze(-1)
            transitions = pool.map("step", [(i, names[i], action[i]) for i in range(width)])
            reward = tensor([row[1] for row in transitions])
            done = np.asarray([row[2] for row in transitions], bool)
            ended.extend(row[3] for row in transitions if row[3] is not None)
            rollout.append((state, sample, lp, value, reward, tensor(~done)))
            obs[:] = np.array([row[0] for row in transitions])
            if done.any():
                restart(done)
                prefix_cost += int(done.sum())
        states, actions, old_lp, old_v, rewards, alive = map(torch.stack, zip(*rollout, strict=True))
        advantage = torch.zeros_like(rewards)
        gae = torch.zeros(width)
        with torch.no_grad():
            next_v = model.critic(tensor(obs)).squeeze(-1)
        for i in range(args.horizon - 1, -1, -1):
            td = rewards[i] + .99 * next_v * alive[i] - old_v[i]
            gae = td + .99 * .95 * alive[i] * gae
            advantage[i] = gae
            next_v = old_v[i]
        returns = (advantage + old_v).flatten()
        advantage = advantage.flatten()
        advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
        states = states.flatten(end_dim=1)
        actions = actions.flatten(end_dim=1)
        old_lp = old_lp.flatten()
        for _ in range(4):
            for batch in torch.randperm(len(states)).split(128):
                dist = model.distribution(states[batch])
                ratio = torch.exp(dist.log_prob(actions[batch]).sum(-1) - old_lp[batch])
                loss = -torch.minimum(advantage[batch] * ratio,
                                      advantage[batch] * ratio.clamp(.8, 1.2)).mean()
                loss += .5 * (model.critic(states[batch]).squeeze(-1) - returns[batch]).square().mean()
                loss -= .0005 * dist.entropy().sum(-1).mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), .5)
                optimizer.step()
        if run % args.interval == 0 or run == args.rounds:
            checkpoint(run * width * args.horizon)
    best = max(rows, key=lambda row: row["val_recovery"])
    save_json(args.output/"summary.json", dict(first=rows[0], last=rows[-1], best=best,
                                              best_step=best["step"], evaluation_policy=rows[-1]["step"]))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--workers", type=int, default=8, choices=range(1, 9))
    p.add_argument("--rounds", type=int, default=16)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--interval", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--validation-starts", type=int, default=4)
    args = p.parse_args()
    if min(args.rounds, args.horizon, args.interval, args.validation_starts) <= 0:
        p.error("Positive PPO and validation budgets are required")
    args.output.mkdir(parents=True)
    save_json(args.output/"config.json", vars(args) | {"output": str(args.output), "contexts": TRAIN})
    pool = PhysicsPool({}, args.workers, Path(__file__).with_name("s18_physics.py"))
    try:
        train(args, pool)
    finally:
        pool.close()


if __name__ == "__main__":
    main()
