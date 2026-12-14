"""Noisy-label stress test for the tower head (CPU, cached features).

Training labels are degraded by keeping only K random votes per training
image (EVA has ~33). Held-out folds are always scored against the full-vote
means and SEs, so every method is judged against the same clean reference.

Methods (all use the adopted sep_only loss, 15 epochs, mean-pooled head):
  base     raw mean of the K votes, dipIQ x gap pair weights
  d1       + rater offset debias (current recipe; reference)
  se       d1 labels; pair weight = (2 Phi(|dy|/se_pair) - 1) x gap
           (replaces dipIQ); se from the K votes, variance shrunk to pool
  rs       rater model: offset + scale (v = M + o_u + b_u (m - M) + e)
  rsr      rs + per-rater reliability weights 1 / sigma_u^2
  rsr_se   rsr labels + confidence pair weights from the posterior SE
  t_fix    d1 labels pulled 30 % toward a cross-fitted ridge teacher
  t_eb     d1 labels pulled toward the teacher by lambda_i =
           se_i^2 / (se_i^2 + tau^2), tau^2 = var(y - t) - mean(se^2)
  all      rsr labels + t_eb with posterior SE + confidence pair weights
  t_05     d1 labels pulled 50 % toward the teacher
  t_10     head trained on the teacher's cross-fitted predictions only
  ridge    no head: the teacher ridge fitted on all training images and
           scored directly (control: is the gain just a better model?)
  Batch 2, head capacity / regularisation (all on d1 labels, no teacher):
  lin      linear head (standardise -> Linear(D, 1)) with sep_only
  mse      MLP head trained with MSE instead of sep_only
  wd05     MLP head, weight decay 0.5 instead of 0.05
  ep3/5/8  MLP head, 3 / 5 / 8 epochs instead of 15

Rater corruption (env PILOT_NOISE, applied to training votes only):
  bias     20 % of raters shift every vote by +-0.75 (sign per rater)
  careless 10 % of raters vote uniformly at random on the score grid
Corrupted raters depend only on the seed, so methods stay paired.

Noise realisation (vote subset) depends only on (K, fold, seed), so all
methods at one K see the same votes and differences are paired.

usage: python -I noisy_pilot.py <lora-sft-root> <K|all> <method> [method...]
env:   PILOT_THREADS, PILOT_SEEDS (default 2), PILOT_FOLDS (default 5),
       PILOT_NOISE (none | bias | careless)
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT, K_ARG, METHODS = sys.argv[1], sys.argv[2], sys.argv[3:]
if not METHODS:
    raise SystemExit("no methods given")

# Reuse data loading, head, metrics and schedule from sep_pilot (everything
# above its main block). Nothing in the repo is imported or changed.
_src = (HERE / "sep_pilot.py").read_text(encoding="utf-8").split('if MODE == "replicate":')[0]
sys.argv = [str(HERE / "sep_pilot.py"), ROOT, "lib"]
sp: dict = {"__name__": "sep_pilot_lib"}
exec(compile(_src, "sep_pilot.py", "exec"), sp)
sys.argv = [__file__, ROOT, K_ARG, *METHODS]

X_all, Y_all, SE_all, ids = sp["X_all"], sp["Y_all"], sp["SE_all"], sp["ids"]
votes, vote_users = sp["votes"], sp["vote_users"]
Head, metrics, warmup_cosine = sp["Head"], sp["metrics"], sp["warmup_cosine"]
dipiq_weight, pair_terms, pearson, fit_isotonic = (sp["dipiq_weight"], sp["pair_terms"],
                                                   sp["pearson"], sp["fit_isotonic"])
EPOCHS = 15
SEEDS = tuple(range(1, int(os.environ.get("PILOT_SEEDS", "2")) + 1))
N_FOLDS = int(os.environ.get("PILOT_FOLDS", "5"))
BATCH, LR, WD, WARM = 16, 3e-4, 0.05, 0.05
NU = 4.0          # pseudo-observations for shrinking per-image vote variance
SHRINK_O = 5.0    # rater offset prior strength (as d1)
SHRINK_B = 10.0   # rater scale prior strength, in typical-image units
SHRINK_S = 5.0    # rater residual variance prior strength
T_FIX = 0.3
HEAD_VARIANTS = {"lin", "mse", "wd05", "ep3", "ep5", "ep8"}
KNOWN = {"base", "d1", "se", "rs", "rsr", "rsr_se", "t_fix", "t_eb", "all", "t_05", "t_10",
         "ridge"} | HEAD_VARIANTS
NOISE = os.environ.get("PILOT_NOISE", "none")
if NOISE not in ("none", "bias", "careless"):
    raise SystemExit(f"unknown PILOT_NOISE {NOISE}")
BIAS_FRAC, BIAS_SHIFT, CARELESS_FRAC = 0.2, 0.75, 0.1
T_RATIO = {"t_fix": T_FIX, "t_05": 0.5, "t_10": 1.0}
bad = [m for m in METHODS if m not in KNOWN]
if bad:
    raise SystemExit(f"unknown methods {bad}")
NORM = torch.distributions.Normal(0.0, 1.0)


# ---------------------------------------------------------------- noisy votes
ALL_RATERS = sorted({u for us in vote_users.values() for u in us})


def corrupt_raters(seed: int) -> dict[str, float | None]:
    """Rater -> shift (bias) or None (careless). Depends only on the seed."""
    rng = random.Random(55555 + seed)
    if NOISE == "bias":
        bad = rng.sample(ALL_RATERS, round(BIAS_FRAC * len(ALL_RATERS)))
        return {u: rng.choice((-BIAS_SHIFT, BIAS_SHIFT)) for u in bad}
    if NOISE == "careless":
        return {u: None for u in rng.sample(ALL_RATERS, round(CARELESS_FRAC * len(ALL_RATERS)))}
    return {}


def sample_votes(tr: list[int], k: int | None, rng: random.Random, bad: dict):
    """Per training image: list of (user, aes, tech) for K random votes (all if None)."""
    out = []
    for i in tr:
        a, q = votes[ids[i]]
        us = vote_users[ids[i]]
        idx = list(range(len(a))) if k is None else rng.sample(range(len(a)), min(k, len(a)))
        xs = []
        for p in idx:
            u, va, vq = us[p], a[p], q[p]
            if u in bad:
                if bad[u] is None:  # careless: uniform on each score's grid
                    va = 1 + 0.4 * rng.randint(0, 10); vq = 1 + 4 * (rng.randint(1, 4) - 1) / 3
                else:
                    va = min(5.0, max(1.0, va + bad[u])); vq = min(5.0, max(1.0, vq + bad[u]))
            xs.append((u, va, vq))
        out.append(xs)
    return out


def raw_labels(vs):
    y = torch.tensor([[st.fmean(v[1] for v in xs), st.fmean(v[2] for v in xs)] for xs in vs])
    # per-image SE with the vote variance shrunk toward the pooled variance
    se = torch.zeros_like(y)
    for c in range(2):
        var_i = [st.variance([v[1 + c] for v in xs]) if len(xs) > 1 else float("nan") for xs in vs]
        pool = st.fmean(x for x in var_i if not math.isnan(x))
        for j, xs in enumerate(vs):
            n = len(xs)
            vi = 0.0 if math.isnan(var_i[j]) else var_i[j]
            s2 = ((n - 1) * vi + NU * pool) / (n - 1 + NU)
            se[j, c] = math.sqrt(s2 / n)
    return y, se


def offset_debias(vs, rounds=5):
    """Same additive offset model as sep_pilot.debiased_labels, on the given votes."""
    out = torch.zeros(len(vs), 2)
    for c in range(2):
        m = [st.fmean(v[1 + c] for v in xs) for xs in vs]
        for _ in range(rounds):
            res = defaultdict(list)
            for xs, mi in zip(vs, m):
                for v in xs:
                    res[v[0]].append(v[1 + c] - mi)
            off = {u: sum(r) / (len(r) + SHRINK_O) for u, r in res.items()}
            m = [st.fmean(v[1 + c] - off[v[0]] for v in xs) for xs in vs]
        out[:, c] = torch.tensor(m)
    return out


def rater_model(vs, reliability: bool, rounds=10):
    """v = M + o_u + b_u (m_i - M) + e,  e ~ N(0, sigma_u^2).

    Alternates: per-rater (o_u, b_u, sigma_u^2) with shrinkage toward
    (0, 1, pooled), then m_i as the precision-weighted mean of
    M + (v - M - o_u) / b_u. Returns labels and posterior SE per image.
    """
    y = torch.zeros(len(vs), 2); se = torch.zeros(len(vs), 2)
    for c in range(2):
        m = [st.fmean(v[1 + c] for v in xs) for xs in vs]
        M = st.fmean(m)
        var_m = st.pvariance(m)
        by_u = defaultdict(list)  # u -> [(image j, vote)]
        for j, xs in enumerate(vs):
            for v in xs:
                by_u[v[0]].append((j, v[1 + c]))
        o = {u: 0.0 for u in by_u}; b = {u: 1.0 for u in by_u}
        s2 = {u: 1.0 for u in by_u}
        for _ in range(rounds):
            # residual variance pooled over all votes under current params
            res_all = [vv - M - o[u] - b[u] * (m[j] - M) for u, xs in by_u.items() for j, vv in xs]
            s2_pool = st.fmean(r * r for r in res_all)
            for u, xs in by_u.items():
                n = len(xs)
                for _inner in range(2):
                    o[u] = sum(vv - M - b[u] * (m[j] - M) for j, vv in xs) / (n + SHRINK_O)
                    sxx = sum((m[j] - M) ** 2 for j, _ in xs)
                    sxy = sum((m[j] - M) * (vv - M - o[u]) for j, vv in xs)
                    kb = SHRINK_B * var_m
                    b[u] = min(3.0, max(0.3, (sxy + kb) / (sxx + kb)))
                rr = sum((vv - M - o[u] - b[u] * (m[j] - M)) ** 2 for j, vv in xs)
                s2[u] = (rr + SHRINK_S * s2_pool) / (n + SHRINK_S) if reliability else s2_pool
            # anchor the scale of the latent: count-weighted mean o = 0, b = 1
            cnt = {u: len(xs) for u, xs in by_u.items()}
            tot = sum(cnt.values())
            mo = sum(o[u] * cnt[u] for u in by_u) / tot
            mb = sum(b[u] * cnt[u] for u in by_u) / tot
            for u in by_u:
                o[u] -= mo; b[u] /= mb
            new_m, new_se = [], []
            for xs in vs:
                num = den = 0.0
                for v in xs:
                    u = v[0]
                    w = b[u] ** 2 / s2[u]
                    num += w * (M + (v[1 + c] - M - o[u]) / b[u]); den += w
                new_m.append(num / den); new_se.append(math.sqrt(1.0 / den))
            m = new_m
        y[:, c] = torch.tensor(m); se[:, c] = torch.tensor(new_se)
    return y, se


def ridge_direct(Xtr, ytr, Xte):
    """Ridge on all training images (lambda chosen by cross-fitting), predicting Xte."""
    mu = Xtr.mean(0); sd = torch.where(Xtr.std(0) > 1e-12, Xtr.std(0), torch.ones(Xtr.shape[1]))
    A = ((Xtr - mu) / sd).double(); B = ((Xte - mu) / sd).double()
    K = A @ A.T; n = len(A); base = K.trace() / n
    fold = torch.arange(n) % 5
    Y = ytr.double(); best_mse = None; best_lam = None
    for lam_scale in (0.03, 0.1, 0.3, 1.0):
        pred = torch.zeros_like(Y)
        for f in range(5):
            a = fold != f; bm = fold == f
            ym = Y[a].mean(0)
            alpha = torch.linalg.solve(K[a][:, a] + lam_scale * base * torch.eye(int(a.sum()), dtype=K.dtype),
                                       Y[a] - ym)
            pred[bm] = K[bm][:, a] @ alpha + ym
        mse = ((pred - Y) ** 2).mean(0)
        if best_mse is None:
            best_mse = mse.clone(); best_lam = torch.full((2,), lam_scale, dtype=K.dtype)
        else:
            better = mse < best_mse
            best_mse[better] = mse[better]; best_lam[better] = lam_scale
    out_tr = torch.zeros_like(Y); out_te = torch.zeros(len(B), 2, dtype=K.dtype)
    ym = Y.mean(0)
    for c in range(2):
        alpha = torch.linalg.solve(K + best_lam[c] * base * torch.eye(n, dtype=K.dtype), Y[:, c] - ym[c])
        out_tr[:, c] = K @ alpha + ym[c]; out_te[:, c] = B @ (A.T @ alpha) + ym[c]
    return out_tr.float(), out_te.float()


def ridge_teacher(X: torch.Tensor, y: torch.Tensor, folds=5) -> torch.Tensor:
    """Cross-fitted dual ridge per score; lambda picked by OOF MSE on the noisy labels."""
    Xs = (X - X.mean(0)) / torch.where(X.std(0) > 1e-12, X.std(0), torch.ones(X.shape[1]))
    Xs = Xs.double(); Y = y.double()
    n = len(Xs)
    fold = torch.arange(n) % folds
    K = Xs @ Xs.T
    base = K.trace() / n
    best = None
    for lam_scale in (0.03, 0.1, 0.3, 1.0):
        pred = torch.zeros_like(Y)
        for f in range(folds):
            a = fold != f; bm = fold == f
            Ka = K[a][:, a]
            ym = Y[a].mean(0)
            alpha = torch.linalg.solve(Ka + lam_scale * base * torch.eye(int(a.sum()), dtype=K.dtype),
                                       Y[a] - ym)
            pred[bm] = K[bm][:, a] @ alpha + ym
        mse = ((pred - Y) ** 2).mean(0)  # per score
        if best is None:
            best = (mse.clone(), pred.clone())
        else:
            better = mse < best[0]
            best[0][better] = mse[better]
            best[1][:, better] = pred[:, better]
    return best[1].float()


def eb_blend(y, se, t):
    """Posterior-mean style shrink of noisy labels toward the teacher."""
    out = y.clone(); lam_out = torch.zeros_like(y)
    for c in range(2):
        r = y[:, c] - t[:, c]
        tau2 = max(float(r.var()) - float((se[:, c] ** 2).mean()), 1e-4)
        lam = se[:, c] ** 2 / (se[:, c] ** 2 + tau2)
        out[:, c] = y[:, c] + lam * (t[:, c] - y[:, c])
        lam_out[:, c] = lam
    return out, lam_out


def build_labels(method, vs, Xtr):
    """-> (labels [n,2], se [n,2] or None for pair weights, info dict)."""
    info = {}
    if method == "base":
        y, _ = raw_labels(vs); return y, None, info
    if method in ("d1", "se", "t_fix", "t_eb", "t_05", "t_10", "ridge") or method in HEAD_VARIANTS:
        y = offset_debias(vs)
        _, se = raw_labels(vs)
        if method == "d1" or method in HEAD_VARIANTS:
            return y, None, info
        if method in ("se", "ridge"):
            return y, se, info
        t = ridge_teacher(Xtr, y)
        if method in T_RATIO:
            return y + T_RATIO[method] * (t - y), None, info
        yb, lam = eb_blend(y, se, t)
        info["lam_mean"] = lam.mean(0).tolist()
        return yb, None, info
    if method == "rs":
        y, _ = rater_model(vs, reliability=False); return y, None, info
    y, se = rater_model(vs, reliability=True)
    if method == "rsr":
        return y, None, info
    if method == "rsr_se":
        return y, se, info
    t = ridge_teacher(Xtr, y)           # method == "all"
    yb, lam = eb_blend(y, se, t)
    info["lam_mean"] = lam.mean(0).tolist()
    return yb, se, info


# ---------------------------------------------------------------- loss
def sep_loss(p, y, se=None):
    """sep_only: RankNet with weight = conf x |dy| / mean|dy|.

    conf = dipIQ(|dy|) when se is None, else 2 Phi(|dy| / se_pair) - 1.
    """
    dp, dy = pair_terms(p, y)
    gap = dy.abs()
    if se is None:
        conf = dipiq_weight(gap)
    else:
        iu = torch.triu_indices(p.shape[0], p.shape[0], 1)
        sd = torch.sqrt(se[iu[0]] ** 2 + se[iu[1]] ** 2).clamp_min(1e-6)
        conf = 2 * NORM.cdf(gap / sd) - 1
    w = conf * gap / (gap.mean() + 1e-8)
    loss = nn.functional.softplus(-torch.sign(dy) * dp)
    return (w * loss).sum() / (w.sum() + 1e-8)


def train_eval(method, tr, te, seed, vs):
    random.seed(seed); torch.manual_seed(seed)
    Xtr, Xte = X_all[tr], X_all[te]
    t0 = time.time()
    ytr, se_pair, info = build_labels(method, vs, Xtr)
    info["label_s"] = round(time.time() - t0, 1)
    if method == "ridge":
        return score(*ridge_direct(Xtr, ytr, Xte), ytr, tr, te, info)
    head = Head(Xtr.shape[1], Xtr.mean(0), Xtr.std(0))
    if method == "lin":
        head.heads = nn.ModuleList(nn.Linear(Xtr.shape[1], 1) for _ in range(2))
    wd = 0.5 if method == "wd05" else WD
    epochs = int(method[2:]) if method in ("ep3", "ep5", "ep8") else EPOCHS
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=wd)
    steps = Xtr.shape[0] // BATCH
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(steps * epochs, int(steps * epochs * WARM)))
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        head.train()
        for b in torch.randperm(Xtr.shape[0], generator=g)[: steps * BATCH].split(BATCH):
            pred = head(Xtr[b])
            if method == "mse":
                loss = nn.functional.mse_loss(pred, ytr[b])
            else:
                loss = sum(sep_loss(pred[:, c], ytr[b, c], None if se_pair is None else se_pair[b, c])
                           for c in range(2))
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step(); sched.step()
    head.eval()
    with torch.no_grad():
        ptr = head(Xtr); pte = head(Xte)
    return score(ptr, pte, ytr, tr, te, info)


def score(ptr, pte, ytr, tr, te, info):
    out = {"info": info}
    yte = Y_all[te]
    for c, dim in enumerate(("aes", "tech")):
        a_tr = ptr[:, c].tolist(); y_tr = ytr[:, c].tolist()
        bb = pearson(a_tr, y_tr) * st.pstdev(y_tr) / st.pstdev(a_tr)
        aa = st.fmean(y_tr) - bb * st.fmean(a_tr)
        m = metrics(pte[:, c].tolist(), yte[:, c].tolist(), SE_all[te, c].tolist(),
                    lambda v, aa=aa, bb=bb: [aa + bb * x for x in v], fit_isotonic(a_tr, y_tr), dim)
        # label quality: correlation of the training labels with the full-vote means
        m["label_r"] = pearson(y_tr, Y_all[tr, c].tolist())
        out[dim] = m
        out[dim + "_pred"] = pte[:, c].tolist()
    return out


# ---------------------------------------------------------------- main
k = None if K_ARG == "all" else int(K_ARG)
rnd = random.Random(0); perm = list(range(len(ids))); rnd.shuffle(perm)
folds = [perm[f::5] for f in range(5)]  # same folds as sep_pilot cv
results = defaultdict(list)
print(f"K={K_ARG} noise={NOISE} methods={METHODS} seeds={SEEDS} folds={N_FOLDS} threads={torch.get_num_threads()}",
      flush=True)
for f in range(N_FOLDS):
    te = folds[f]; tr = [i for ff in folds[:f] + folds[f + 1:] for i in ff]
    for seed in SEEDS:
        bad = corrupt_raters(seed)
        vs = sample_votes(tr, k, random.Random(7919 * f + 104729 * seed + (k or 0)), bad)
        for method in METHODS:
            t0 = time.time()
            r = train_eval(method, tr, te, seed, vs)
            r["fold"], r["seed"], r["te"] = f, seed, te
            results[method].append(r)
            print(f"K={K_ARG} fold {f} seed {seed} {method:7s} "
                  f"aes c0 {r['aes']['c0']:.4f} srcc {r['aes']['srcc']:.4f} | "
                  f"tech c0 {r['tech']['c0']:.4f} srcc {r['tech']['srcc']:.4f} | "
                  f"label_r {r['aes']['label_r']:.3f}/{r['tech']['label_r']:.3f} "
                  f"{r['info']} {time.time() - t0:.0f}s", flush=True)

keys = ["c0", "auc_ds", "srcc", "cpir0.4", "cpir0.8", "buried_raised", "label_r"]
summary = {m: {dim: {key: st.fmean(r[dim][key] for r in rs) for key in keys} for dim in ("aes", "tech")}
           for m, rs in results.items()}
tag = "" if NOISE == "none" else f"_{NOISE}"
out = HERE / "noisy_out" / f"noisy_K{K_ARG}{tag}_{'-'.join(METHODS)}.json"
out.parent.mkdir(exist_ok=True)
json.dump({"K": K_ARG, "noise": NOISE, "methods": METHODS, "seeds": SEEDS, "folds": N_FOLDS,
           "summary": summary, "runs": results}, open(out, "w", encoding="utf-8"))
print("wrote", out)
for dim in ("aes", "tech"):
    print(f"\n== {dim}  K={K_ARG}")
    print("method   " + "  ".join(f"{x:>9s}" for x in keys))
    for m in METHODS:
        print(f"{m:8s} " + "  ".join(f"{summary[m][dim][x]:9.4f}" for x in keys))
