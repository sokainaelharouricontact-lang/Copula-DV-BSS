from __future__ import annotations

import time

import numpy as np
import torch


def _sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def power_whiten(z, r):
    z = z - z.mean(0)
    c = z.T @ z / len(z)
    w = torch.zeros_like(c)
    for j in range(z.shape[1]):
        v = r[:, j:j + 1]
        for _ in range(50):
            v = c @ v
            v = v / torch.linalg.norm(v)
        eigen = torch.linalg.norm(c @ v)
        outer = v @ v.T
        c = c - eigen * outer
        w = w + outer / torch.sqrt(eigen)
    return z @ w.T, w


def loss_all(net, z, permutations):
    terms = []
    for i in range(z.shape[1]):
        rest = torch.cat([z[:, :i], z[:, i + 1:]], 1)
        single = z[:, i:i + 1]
        perm = permutations[i]
        joint = torch.cat([single, rest], 1)
        negative = torch.cat([single[perm], rest], 1)
        terms.append(net(joint).mean() - torch.log(torch.exp(net(negative)).mean()))
    return sum(terms)


def run_gb_ica_multivariate(X, device="cuda", max_estimator_steps=7000, seed=42):
    _sync(device)
    t0 = time.perf_counter()
    torch.manual_seed(int(seed))
    np_rng = np.random.default_rng(int(seed))
    x = torch.tensor(np.asarray(X, dtype=np.float32), device=device)
    d = x.shape[1]
    encoder = torch.nn.Linear(d, d).to(device)
    torch.nn.init.xavier_uniform_(encoder.weight)
    torch.nn.init.zeros_(encoder.bias)
    r = torch.tensor(np_rng.normal(size=(d, d)).astype(np.float32), device=device)
    permutations = [torch.tensor(np.argsort(np_rng.permutation(len(x))), device=device) for _ in range(d)]
    layers = []
    for j in range(7):
        layer = torch.nn.Linear(d if j == 0 else 64, 64).to(device)
        torch.nn.init.xavier_uniform_(layer.weight)
        torch.nn.init.constant_(layer.bias, 0.1)
        layers.append(layer)
        if j < 6:
            layers.append(torch.nn.LeakyReLU(0.2))
    net = torch.nn.Sequential(*layers).to(device)
    om = torch.optim.NAdam(net.parameters(), lr=0.005)
    oe = torch.optim.NAdam(encoder.parameters(), lr=0.005)
    enc_steps = 0
    for k in range(int(max_estimator_steps)):
        with torch.no_grad():
            z, _ = power_whiten(encoder(x), r)
        value = -loss_all(net, z, permutations) + 0.0005 * sum((p * p).sum() for p in net.parameters())
        om.zero_grad(set_to_none=True)
        value.backward()
        om.step()
        if k % 7 == 0:
            for p in net.parameters():
                p.requires_grad_(False)
            z, _ = power_whiten(encoder(x), r)
            objective = loss_all(net, z, permutations)
            oe.zero_grad(set_to_none=True)
            objective.backward()
            oe.step()
            enc_steps += 1
            for p in net.parameters():
                p.requires_grad_(True)
    with torch.no_grad():
        _, white = power_whiten(encoder(x), r)
        W = (white @ encoder.weight).cpu().numpy().astype(np.float64)
    _sync(device)
    elapsed = time.perf_counter() - t0
    Xn = np.asarray(X, dtype=np.float64)
    Y = (Xn - Xn.mean(0)) @ W.T
    return {"name": "GB-ICA (multivariate port)", "Y": Y, "W": W, "elapsed": float(elapsed),
            "meta": {"implementation": "R1/remaining/src/gbica_publication.py port", "encoder_updates": enc_steps,
                     "estimator_steps": int(max_estimator_steps), "critic_parameters":
                     int(sum(p.numel() for p in net.parameters())), "seed": int(seed)}}
