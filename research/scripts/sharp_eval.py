"""Evaluate the synthetic sharpness pilot (output of sharp_extract.py).

Blur scores compared (higher = blurrier):
  classical, no training: -log(metric) for each Laplacian / Tenengrad / FFT measure
  eva_tech   the current route: sep_only + debiased head trained on EVA technical
             scores, applied to the 1 MP global features (score negated)
  ridge_*    ridge regression on blur sigma, 5-fold by photo (all variants of a
             photo in the same fold), features: global 1 MP, crops, both,
             or the classical metric vector

Reported on out-of-fold predictions:
  within     same photo: P(blurred variant scores blurrier than its original)
  nr_auc     no reference: AUC of variant v (photo i) vs original (photo j != i),
             i.e. can a single photo be judged without its sharp version
  noise      same for noise-only variants (0.5 = noise ignored, > 0.5 = noise
             mistaken for blur, < 0.5 = noise mistaken for extra sharpness)

usage: python -I sharp_eval.py PARTS_DIR EVA_ROOT
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics as st
import sys
from pathlib import Path

import torch

PARTS, EVA_ROOT = Path(sys.argv[1]), sys.argv[2]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = ["sep_pilot.py", EVA_ROOT, "lib"]
import sep_pilot as sp  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", "8")))
recs = [r for p in sorted(PARTS.glob("part_*.pt")) for r in torch.load(p, weights_only=False)]
photos = sorted({r["idx"] for r in recs})
variants = []
for r in recs:
    if r["variant"] not in variants:
        variants.append(r["variant"])
print(f"{len(recs)} records, {len(photos)} photos, variants {variants}", flush=True)

G = torch.stack([r["global"].float() for r in recs])
C = torch.stack([r["crops"].float().mean(0) for r in recs])
MKEYS = sorted(recs[0]["metrics"])
M = torch.tensor([[math.log(max(r["metrics"][k], 1e-12)) for k in MKEYS] for r in recs])
blur = torch.tensor([r["blur"] for r in recs])
pid = [r["idx"] for r in recs]
var = [r["variant"] for r in recs]

# ---------------------------------------------------------------- 5-fold by photo
rnd = random.Random(0); order = photos[:]; rnd.shuffle(order)
fold_of = {p: i % 5 for i, p in enumerate(order)}
fold = torch.tensor([fold_of[p] for p in pid])


def ridge_oof(X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Out-of-fold ridge predictions; alpha picked by inner 4-fold on each train fold."""
    X = X.double(); y = y.double()
    out = torch.zeros(len(y), dtype=torch.float64)

    def fit_pred(Xtr, ytr, Xte, alpha):
        mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
        A, B = (Xtr - mu) / sd, (Xte - mu) / sd
        ym = ytr.mean()
        Kt = A @ A.T
        w = torch.linalg.solve(Kt + alpha * torch.eye(len(A), dtype=A.dtype), ytr - ym)
        return B @ (A.T @ w) + ym

    alphas = [10.0 ** k for k in range(-1, 6)]
    for f in range(5):
        tr = (fold != f).nonzero().flatten(); te = (fold == f).nonzero().flatten()
        inner = fold[tr]
        best, best_a = -1e9, alphas[0]
        for a in alphas:
            pr = torch.zeros(len(tr), dtype=torch.float64)
            ks = sorted(set(inner.tolist()))
            for g in ks:
                itr = (inner != g).nonzero().flatten(); ite = (inner == g).nonzero().flatten()
                pr[ite] = fit_pred(X[tr][itr], y[tr][itr], X[tr][ite], a)
            sc = -float(((pr - y[tr]) ** 2).mean())
            if sc > best:
                best, best_a = sc, a
        out[te] = fit_pred(X[tr], y[tr], X[te], best_a)
    return out.float()


# ---------------------------------------------------------------- EVA technical head
def eva_tech_scores() -> torch.Tensor:
    torch.manual_seed(0); random.seed(0)
    tr = list(range(len(sp.ids)))
    y = sp.debiased_labels(tr)
    X = sp.X_all
    head = sp.Head(X.shape[1], X.mean(0), X.std(0))
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=0.05)
    steps = len(tr) // 16
    sched = torch.optim.lr_scheduler.LambdaLR(opt, sp.warmup_cosine(steps * 15, int(steps * 15 * 0.05)))
    g = torch.Generator().manual_seed(0)
    for _ in range(15):
        head.train()
        for b in torch.randperm(len(tr), generator=g)[: steps * 16].split(16):
            loss = sp.batch_loss("sep_only", head(X[b]), torch.zeros_like(y[b]), y[b], None, None)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step(); sched.step()
    head.eval()
    with torch.no_grad():
        return -head(G)[:, 1]  # technical column, negated -> higher = blurrier


scores: dict[str, torch.Tensor] = {}
for k in ("full_lapvar", "full_ten", "full_lap_p90", "full_lap_max", "full_lapn_p90",
          "1mp_lapvar", "1mp_lap_p90", "crop_lapvar", "crop_ten", "crop_lapn_p90", "crop_hf"):
    scores[f"algo:{k}"] = -M[:, MKEYS.index(k)]
scores["eva_tech(1MP)"] = eva_tech_scores()
print("eva head done", flush=True)
scores["ridge:algo"] = ridge_oof(M, blur)
scores["ridge:global(1MP)"] = ridge_oof(G, blur)
scores["ridge:crops"] = ridge_oof(C, blur)
scores["ridge:global+crops"] = ridge_oof(torch.cat([G, C], 1), blur)
scores["ridge:crops+algo"] = ridge_oof(torch.cat([C, M], 1), blur)
print("ridge done", flush=True)


# ---------------------------------------------------------------- metrics
def auc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).double() + 0.5 * (d == 0).double()).mean())


idx = {(p, v): i for i, (p, v) in enumerate(zip(pid, var))}
res = {}
show = ["g0.7", "g1.0", "g1.5", "g2.0", "g3.0", "m5", "m9", "g1.5n4", "n4", "n8"]
for name, s in scores.items():
    row = {}
    for v in show:
        pairs = [(idx[(p, "orig")], idx[(p, v)]) for p in photos if (p, v) in idx]
        within = st.fmean([1.0 if s[b] > s[a] else 0.5 if s[b] == s[a] else 0.0 for a, b in pairs])
        pos = torch.stack([s[b] for _, b in pairs]); neg = torch.stack([s[a] for a, _ in pairs])
        # no-reference: exclude same-photo pairs by averaging over off-diagonal only
        d = pos[:, None] - neg[None, :]
        off = ~torch.eye(len(pos), dtype=torch.bool)
        nr = float((((d > 0).double() + 0.5 * (d == 0).double()))[off].mean())
        row[v] = (within, nr)
    res[name] = row

print("\nwithin-photo (same photo, blurred vs its original) / no-reference AUC (vs other photos' originals)")
print("%-22s" % "score" + "".join("%13s" % v for v in show))
for name, row in res.items():
    print("%-22s" % name + "".join("  %.2f / %.2f" % row[v] for v in show))
json.dump({k: {v: list(x) for v, x in r.items()} for k, r in res.items()},
          open("sharp_eval_results.json", "w"), indent=1)
print("wrote sharp_eval_results.json")
