"""BID: subject-located crops vs gradient-energy crops vs 1 MP global features.

Ridge on MOS, out-of-fold over 4 repeated 5-fold splits (same splits and alpha
search as bid_eval.py / bid_sub.py). SRCC overall, by subject source, by MOS
band; paired image bootstrap (split 0) for the key differences.

usage: python -I bid_subj_eval.py BID_FEATS_PT BID_SUBJ_PT
"""

from __future__ import annotations

import sys

import torch

base = {r["name"]: r for r in torch.load(sys.argv[1], weights_only=False)}
subj = torch.load(sys.argv[2], weights_only=False)
names = [r["name"] for r in subj]
if set(names) != set(base):
    raise RuntimeError("image sets differ between feature files")
N = len(names)
mos = torch.tensor([base[n]["mos"] for n in names], dtype=torch.float64)
src = [r["source"] for r in subj]
G = torch.stack([base[n]["global"].float() for n in names]).double()
CG = torch.stack([base[n]["crops"].float().mean(0) for n in names]).double()
CS = torch.stack([r["crops"].float().mean(0) for r in subj]).double()
F = {"global(1MP)": G, "grad_crops": CG, "subj_crops": CS,
     "global+grad": torch.cat([G, CG], 1), "global+subj": torch.cat([G, CS], 1)}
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


# splits keyed by name order of bid_feats.pt so they match bid_sub.py
order = list(base)
pos = torch.tensor([order.index(n) for n in names])
oof = {k: [] for k in F}
for sd in range(4):
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(100 + sd))
    fold0 = torch.empty(N, dtype=torch.long); fold0[perm] = torch.arange(N) % 5
    fold = fold0[pos]
    for k, X in F.items():
        o = torch.zeros(N, dtype=torch.float64)
        for f in range(5):
            tr = (fold != f).nonzero().flatten(); te = (fold == f).nonzero().flatten()
            o[te] = fit_pred(X[tr], mos[tr], X[te], pick_alpha(X[tr], mos[tr], fold[tr]))
        oof[k].append(o)
    print(f"split {sd} done", flush=True)

subsets = {"all": torch.ones(N, dtype=torch.bool), "MOS>=3": mos >= 3, "MOS<3": mos < 3}
for s in ("face", "salient", "exif", "none"):
    m = torch.tensor([x == s for x in src])
    if int(m.sum()) >= 20:
        subsets[f"src={s}"] = m
print("\n%-14s" % "subset" + "".join("%13s" % k for k in F) + "      n")
for s, m in subsets.items():
    vals = [sum(srcc(o[m], mos[m]) for o in oof[k]) / 4 for k in F]
    print("%-14s" % s + "".join("%13.3f" % v for v in vals) + "%7d" % int(m.sum()))


def boot(a, b, m, B=1000):
    idx = m.nonzero().flatten()
    g = torch.Generator().manual_seed(7)
    d = []
    for _ in range(B):
        i = idx[torch.randint(0, len(idx), (len(idx),), generator=g)]
        d.append(srcc(oof[a][0][i], mos[i]) - srcc(oof[b][0][i], mos[i]))
    d = torch.tensor(d)
    return float(d.mean()), float(d.quantile(0.025)), float(d.quantile(0.975)), float((d <= 0).double().mean())


print("\npaired bootstrap of SRCC difference (split 0): mean [95% CI] P(<=0)")
for a, b, s in (("subj_crops", "grad_crops", "all"), ("subj_crops", "grad_crops", "MOS>=3"),
                ("subj_crops", "global(1MP)", "all"), ("global+subj", "global(1MP)", "all"),
                ("global+subj", "global(1MP)", "MOS>=3")):
    m, lo, hi, p = boot(a, b, subsets[s])
    print("%-36s %-7s %+.3f [%+.3f, %+.3f]  P=%.3f" % (f"{a} - {b}", s, m, lo, hi, p))
print("sources:", {s: src.count(s) for s in sorted(set(src))})
