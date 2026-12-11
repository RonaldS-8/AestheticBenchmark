"""BID subsets: does crops vs global change for subtle blur or high resolution?

Out-of-fold ridge predictions on MOS (4 repeated 5-fold splits, as bid_eval.py),
then SRCC inside subsets: MOS >= 3 (mild / no blur), MOS < 3, image >= 3 MP,
image < 2 MP. Also checks crop placement bias: on low-MOS images, are the
gradient-energy crops sharper than the image as a whole (crop_lapvar vs
full_lapvar)?

usage: python -I bid_sub.py BID_PT
"""

from __future__ import annotations

import math
import sys

import torch

bid = torch.load(sys.argv[1], weights_only=False)
N = len(bid)
mos = torch.tensor([r["mos"] for r in bid], dtype=torch.float64)
mp = torch.tensor([r["size"][0] * r["size"][1] / 1e6 for r in bid], dtype=torch.float64)
G = torch.stack([r["global"].float() for r in bid]).double()
C = torch.stack([r["crops"].float().mean(0) for r in bid]).double()
F = {"global(1MP)": G, "crops": C, "global+crops": torch.cat([G, C], 1)}
ALPHAS = [10.0 ** k for k in range(-1, 6)]


def fit_pred(Xtr, ytr, Xte, alpha):
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = ytr.mean()
    w = torch.linalg.solve(A @ A.T + alpha * torch.eye(len(A), dtype=A.dtype), ytr - ym)
    return B @ (A.T @ w) + ym


def pick_alpha(X, y, groups):
    best, best_a = -1e18, ALPHAS[0]
    for a in ALPHAS:
        pr = torch.zeros(len(y), dtype=torch.float64)
        for g in sorted(set(groups.tolist())):
            tr = (groups != g).nonzero().flatten(); te = (groups == g).nonzero().flatten()
            pr[te] = fit_pred(X[tr], y[tr], X[te], a)
        sc = -float(((pr - y) ** 2).mean())
        if sc > best:
            best, best_a = sc, a
    return best_a


def avg_rank(x):
    s, idx = x.sort()
    r = torch.empty_like(x)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and s[j + 1] == s[i]:
            j += 1
        r[idx[i:j + 1]] = (i + j) / 2
        i = j + 1
    return r


def srcc(a, b):
    a, b = avg_rank(a), avg_rank(b)
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()))


oof = {k: [] for k in F}
for sd in range(4):
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(100 + sd))
    fold = torch.empty(N, dtype=torch.long); fold[perm] = torch.arange(N) % 5
    for k, X in F.items():
        o = torch.zeros(N, dtype=torch.float64)
        for f in range(5):
            tr = (fold != f).nonzero().flatten(); te = (fold == f).nonzero().flatten()
            o[te] = fit_pred(X[tr], mos[tr], X[te], pick_alpha(X[tr], mos[tr], fold[tr]))
        oof[k].append(o)

subsets = {"all": torch.ones(N, dtype=torch.bool), "MOS>=3": mos >= 3, "MOS<3": mos < 3,
           ">=3MP": mp >= 3, "<2MP": mp < 2}
print("%-14s" % "subset" + "".join("%15s" % k for k in F) + "      n")
for s, m in subsets.items():
    vals = [sum(srcc(o[m], mos[m]) for o in oof[k]) / 4 for k in F]
    print("%-14s" % s + "".join("%15.3f" % v for v in vals) + "%7d" % int(m.sum()))

# bootstrap crops - global inside MOS >= 3 (split 0)
m = (mos >= 3).nonzero().flatten()
g = torch.Generator().manual_seed(7)
d = []
for _ in range(1000):
    i = m[torch.randint(0, len(m), (len(m),), generator=g)]
    d.append(srcc(oof["crops"][0][i], mos[i]) - srcc(oof["global(1MP)"][0][i], mos[i]))
d = torch.tensor(d)
print("MOS>=3 crops - global: %+.3f [%+.3f, %+.3f] P(<=0)=%.3f"
      % (float(d.mean()), float(d.quantile(0.025)), float(d.quantile(0.975)), float((d <= 0).double().mean())))

# crop placement bias: log(crop_lapvar / full_lapvar) by MOS band
ratio = torch.tensor([math.log(r["metrics"]["crop_lapvar"] / r["metrics"]["full_lapvar"]) for r in bid])
for lo, hi in ((0, 1.5), (1.5, 3), (3, 5.1)):
    mm = (mos >= lo) & (mos < hi)
    print("MOS %.1f-%.1f: mean log(crop_lapvar/full_lapvar) = %.2f (n=%d)"
          % (lo, hi, float(ratio[mm].mean()), int(mm.sum())))
