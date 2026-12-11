"""Real-blur check on BID: does the synthetic-pilot ranking hold on human MOS?

Scores (higher = sharper / better) compared against BID MOS:
  algo:*        classical metrics, log value, no training
  eva_tech      current route: EVA technical head on 1 MP global features
  syn:*         ridge trained on the synthetic album pilot (target blur sigma),
                applied to BID unchanged (negated) -> zero-shot transfer
  cv:*          ridge on BID MOS itself, 5-fold CV repeated over 4 splits
                (out-of-fold predictions)

Reported: SRCC, PLCC (cv only; linear), clear-pair accuracy (|dMOS| >= 1),
clear-pair inversion rate (|dMOS| >= 2), and a paired image bootstrap for
key differences.

usage: python -I bid_eval.py BID_PT SHARP_PARTS_DIR EVA_ROOT
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path

import torch

BID_PT, PARTS, EVA_ROOT = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = ["sep_pilot.py", EVA_ROOT, "lib"]
import sep_pilot as sp  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", "8")))

bid = torch.load(BID_PT, weights_only=False)
syn = [r for p in sorted(PARTS.glob("part_*.pt")) for r in torch.load(p, weights_only=False)]
MKEYS = sorted(bid[0]["metrics"])
if sorted(syn[0]["metrics"]) != MKEYS:
    raise RuntimeError("metric keys differ between BID and synthetic records")


def feats(recs):
    G = torch.stack([r["global"].float() for r in recs]).double()
    C = torch.stack([r["crops"].float().mean(0) for r in recs]).double()
    M = torch.tensor([[math.log(max(r["metrics"][k], 1e-12)) for k in MKEYS] for r in recs],
                     dtype=torch.float64)
    return {"algo": M, "global(1MP)": G, "crops": C, "global+crops": torch.cat([G, C], 1),
            "crops+algo": torch.cat([C, M], 1)}


FB, FS = feats(bid), feats(syn)
mos = torch.tensor([r["mos"] for r in bid], dtype=torch.float64)
N = len(bid)
print(f"BID {N} images, MOS {float(mos.min()):.2f}..{float(mos.max()):.2f}; "
      f"synthetic {len(syn)} records", flush=True)


def fit_pred(Xtr, ytr, Xte, alpha):
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = ytr.mean()
    w = torch.linalg.solve(A @ A.T + alpha * torch.eye(len(A), dtype=A.dtype), ytr - ym)
    return B @ (A.T @ w) + ym


ALPHAS = [10.0 ** k for k in range(-1, 6)]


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
    n = len(x)
    while i < n:
        j = i
        while j + 1 < n and s[j + 1] == s[i]:
            j += 1
        r[idx[i:j + 1]] = (i + j) / 2
        i = j + 1
    return r


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()))


def srcc(a, b):
    return pearson(avg_rank(a), avg_rank(b))


DM = mos[:, None] - mos[None, :]
CLEAR1 = DM >= 1.0
CLEAR2 = DM >= 2.0


def pair_acc(s, mask):
    d = s[:, None] - s[None, :]
    ok = (d > 0).double() + 0.5 * (d == 0).double()
    return float(ok[mask].mean())


def summary(s):
    return {"srcc": srcc(s, mos), "plcc": pearson(s, mos),
            "acc_d1": pair_acc(s, CLEAR1), "inv_d2": 1 - pair_acc(s, CLEAR2)}


scores: dict[str, torch.Tensor] = {}
for k in ("full_lapvar", "full_ten", "full_lap_p90", "full_lap_max", "full_lapn_p90",
          "1mp_lapvar", "1mp_lap_p90", "crop_lapvar", "crop_ten", "crop_lapn_p90", "crop_hf"):
    scores[f"algo:{k}"] = FB["algo"][:, MKEYS.index(k)]


# ---------------------------------------------------------------- EVA technical head
def eva_tech() -> torch.Tensor:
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
        return head(FB["global(1MP)"].float())[:, 1].double()


scores["eva_tech(1MP)"] = eva_tech()
print("eva head done", flush=True)

# ---------------------------------------------------------------- zero-shot from synthetic
syn_blur = torch.tensor([r["blur"] for r in syn], dtype=torch.float64)
syn_pid = torch.tensor([r["idx"] for r in syn])
grp = torch.tensor([hash(int(p)) % 4 for p in syn_pid])
for name in ("algo", "global(1MP)", "crops", "crops+algo"):
    a = pick_alpha(FS[name], syn_blur, grp)
    scores[f"syn:{name}"] = -fit_pred(FS[name], syn_blur, FB[name], a)
print("synthetic transfer done", flush=True)

# ---------------------------------------------------------------- in-domain CV on MOS
SPLITS = 4
cv_runs: dict[str, list[torch.Tensor]] = {}
for name in ("algo", "global(1MP)", "crops", "global+crops", "crops+algo"):
    X = FB[name]
    runs = []
    for sd in range(SPLITS):
        perm = torch.randperm(N, generator=torch.Generator().manual_seed(100 + sd))
        fold = torch.empty(N, dtype=torch.long)
        fold[perm] = torch.arange(N) % 5
        oof = torch.zeros(N, dtype=torch.float64)
        for f in range(5):
            tr = (fold != f).nonzero().flatten(); te = (fold == f).nonzero().flatten()
            a = pick_alpha(X[tr], mos[tr], fold[tr])
            oof[te] = fit_pred(X[tr], mos[tr], X[te], a)
        runs.append(oof)
    cv_runs[f"cv:{name}"] = runs
    scores[f"cv:{name}"] = runs[0]
    print(f"cv {name} done", flush=True)

# ---------------------------------------------------------------- report
res = {}
print("\n%-22s %7s %7s %8s %8s" % ("score", "SRCC", "PLCC", "acc|d1", "inv|d2"))
for name, s in scores.items():
    if name in cv_runs:
        rows = [summary(r) for r in cv_runs[name]]
        row = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
    else:
        row = summary(s)
    res[name] = row
    print("%-22s %7.3f %7.3f %8.3f %8.4f" % (name, row["srcc"], row["plcc"], row["acc_d1"], row["inv_d2"]))
print("(cv rows: mean over %d repeated 5-fold splits; PLCC of raw scores, algo/eva/syn unmapped)" % SPLITS)


def boot(a_name, b_name, B=1000):
    a, b = scores[a_name], scores[b_name]
    g = torch.Generator().manual_seed(7)
    diffs = []
    for _ in range(B):
        i = torch.randint(0, N, (N,), generator=g)
        diffs.append(srcc(a[i], mos[i]) - srcc(b[i], mos[i]))
    d = torch.tensor(diffs)
    return float(d.mean()), float(d.quantile(0.025)), float(d.quantile(0.975)), float((d <= 0).double().mean())


best_algo = max((k for k in res if k.startswith("algo:")), key=lambda k: res[k]["srcc"])
comps = [("cv:crops", "cv:global(1MP)"), ("cv:crops", f"{best_algo}"), ("cv:crops+algo", "cv:crops"),
         ("cv:crops", "eva_tech(1MP)"), ("syn:crops", "syn:global(1MP)"), ("syn:crops", best_algo)]
print("\npaired image bootstrap of SRCC difference (split 0 for cv rows): mean [95%% CI] P(<=0)")
bres = {}
for a, b in comps:
    m, lo, hi, p = boot(a, b)
    bres[f"{a} - {b}"] = [m, lo, hi, p]
    print("%-40s %+.3f [%+.3f, %+.3f]  P=%.3f" % (f"{a} - {b}", m, lo, hi, p))
json.dump({"scores": res, "bootstrap": bres, "n": N}, open("bid_eval_results.json", "w"), indent=1)
print("wrote bid_eval_results.json")
