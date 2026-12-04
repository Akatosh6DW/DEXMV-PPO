"""Common network fitting for nominal and recovery-aware reference ranking."""

import torch
from torch import nn


def fit_binary(inputs, targets, seed, epochs, mode):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    x = torch.as_tensor(inputs, dtype=torch.float32)
    y = torch.as_tensor(targets, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(),
                        nn.Linear(32, y.shape[1]))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    loss_fn = nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(seed)
    columns = slice(1) if mode == 'nominal' else slice(None)
    probes = []
    for epoch in range(1, epochs+1):
        for batch in torch.randperm(len(x), generator=generator).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(x[batch])[:, columns], y[batch, columns])
            loss.backward()
            optimizer.step()
        if epoch in (1, epochs):
            with torch.no_grad():
                probes.append(dict(epoch=epoch, loss=float(loss_fn(net(x)[:, columns], y[:, columns]))))
    return net, probes


def score(predictions, mode):
    nominal = predictions[:, 0]
    return nominal if mode == 'nominal' else nominal*(.65+.35*predictions[:, 1:].mean(axis=1))
