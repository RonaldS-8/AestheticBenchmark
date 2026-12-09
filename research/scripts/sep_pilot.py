"""Pilot: separation-oriented losses on cached Qwen3.5-4B tower features (CPU).

Replicates the repo head (standardize -> Linear(D,256) -> GELU -> Dropout(0.1)
-> Linear(256,1) per score, AdamW lr 3e-4 wd 0.05, warmup-cosine, batch 16,
30 epochs, grad clip 1.0) and swaps only the loss. Nothing in the repo is
imported or changed.

usage: python -I sep_pilot.py <lora-sft-root> <mode> [configs...]
  mode = replicate  -> official split train->val, current loss, 3 seeds
  mode = cv         -> 5-fold CV on train+val, 3 seeds per config
"""

from __future__ import annotations

import bisect
import csv
import json
import math
import random
import statistics as st
import sys
import time
from collections import defaultdict

import torch
from torch import nn

torch.set_num_threads(int(__import__("os").environ.get("PILOT_THREADS", "6")))
ROOT = sys.argv[1]
MODE = sys.argv[2]
CONFIGS = sys.argv[3:] or ["current", "mse", "dipiq", "margin", "lambda", "fidelity", "sep_only", "amp"]
EPOCHS = int(__import__("os").environ.get("PILOT_EPOCHS", "30"))
SEEDS = tuple(range(1, int(__import__("os").environ.get("PILOT_SEEDS", "3")) + 1))
BATCH, LR, WD, WARM = 16, 3e-4, 0.05, 0.05
TC, TAU, LAM = 0.4, 0.2, 1.0  # 1-5 scale gaps

# ---------------------------------------------------------------- data
saved = torch.load(f"{ROOT}/data/runs/prerun-eva/tower_head/runs/"
                   "qwen35-4b-tower-head-features/features.pt",
                   map_location="cpu", weights_only=True)
X_all = saved["features"].float()
ids = saved["image_ids"]
votes = defaultdict(lambda: ([], []))
vote_users = defaultdict(list)  # image -> rater ids, aligned with votes[image]
with open(f"{ROOT}/data/raw/eva/votes_filtered.csv", encoding="utf-8") as f:
    r = csv.reader(f, delimiter="="); next(r)
    for row in r:
        a, q = votes["photo_%06d" % int(row[0])]
        a.append(1 + 0.4 * float(row[2])); q.append(1 + 4 * (float(row[6]) - 1) / 3)
        vote_users["photo_%06d" % int(row[0])].append(row[1])
Y_all = torch.tensor([[st.fmean(votes[i][0]), st.fmean(votes[i][1])] for i in ids])
SE_all = torch.tensor([[st.stdev(votes[i][k]) / len(votes[i][k]) ** .5 for k in (0, 1)]
                       for i in ids])
N_TRAIN = 3256  # official split: first 3256 train, last 407 val


# ---------------------------------------------------------------- model
class Head(nn.Module):
    def __init__(self, d: int, mean: torch.Tensor, std: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("m", mean)
        self.register_buffer("s", torch.where(std > 1e-12, std, torch.ones_like(std)))
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(d, 256), nn.GELU(),
                                                 nn.Dropout(0.1), nn.Linear(256, 1))
                                   for _ in range(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.m) / self.s
        return torch.cat([h(x) for h in self.heads], 1)


# ---------------------------------------------------------------- losses
def plcc_loss(p, t):
    p = p - p.mean(); t = t - t.mean()
    return (1 - (p * t).sum() / (p.norm() * t.norm() + 1e-8)) / 2


def hinge_rank(p, t):
    n = p.shape[0]
    return torch.relu(-(p[:, None] - p[None, :]) * torch.sign(t[:, None] - t[None, :])).sum() / (n * (n - 1))


def pair_terms(p, raw):
    dp = p[:, None] - p[None, :]
    dy = raw[:, None] - raw[None, :]
    iu = torch.triu_indices(p.shape[0], p.shape[0], 1)
    return dp[iu[0], iu[1]], dy[iu[0], iu[1]]


def dipiq_weight(gap):
    w = 0.5 * (1 - torch.cos(math.pi * gap.clamp(max=TC) / TC))
    return torch.where(gap >= TC, torch.ones_like(gap), w)


def ranknet_weighted(p, raw, extra=None, temp=1.0):
    dp, dy = pair_terms(p, raw)
    w = dipiq_weight(dy.abs())
    if extra == "gap":
        w = w * dy.abs() / (dy.abs().mean() + 1e-8)
    l = nn.functional.softplus(-torch.sign(dy) * dp / temp)
    return (w * l).sum() / (w.sum() + 1e-8)


def ranknet_plain(p, raw):
    """CAIRO-style uniform weights: plain RankNet over all non-tied pairs."""
    dp, dy = pair_terms(p, raw)
    keep = dy != 0
    return nn.functional.softplus(-torch.sign(dy[keep]) * dp[keep]).mean()


def ranklist(p, raw):
    """RankList (Naini et al. 2025): log(1 + sum over ordered pairs exp(-(s_hi - s_lo)))."""
    dp, dy = pair_terms(p, raw)
    keep = dy != 0
    x = -torch.sign(dy[keep]) * dp[keep]
    return torch.logsumexp(torch.cat([x.new_zeros(1), x]), 0)


def margin_hinge(p, raw, zscale):
    dp, dy = pair_terms(p, raw)
    keep = dy.abs() >= TAU
    if keep.sum() == 0:
        return p.sum() * 0
    need = LAM * dy.abs()[keep] / zscale
    return torch.relu(need - torch.sign(dy[keep]) * dp[keep]).mean()


def fidelity(p, raw, se, zscale):
    """UNIQUE-style Thurstone fidelity; target from 1-5 means and SE."""
    dp, dy = pair_terms(p, raw)
    iu = torch.triu_indices(p.shape[0], p.shape[0], 1)
    sd = torch.sqrt(se[iu[0]] ** 2 + se[iu[1]] ** 2)
    nd = torch.distributions.Normal(0.0, 1.0)
    target = nd.cdf(dy / sd)
    # model side: predicted z-gap mapped back to 1-5 units, same noise scale
    pred_p = nd.cdf(dp * zscale / sd).clamp(1e-6, 1 - 1e-6)
    return (1 - torch.sqrt(target * pred_p + 1e-12)
            - torch.sqrt((1 - target) * (1 - pred_p) + 1e-12)).mean()


def batch_loss(cfg, pred, tz, raw, zscale, se=None):
    total = pred.new_zeros(())
    for c in range(2):
        p, t, y = pred[:, c], tz[:, c], raw[:, c]
        mse = torch.mean((p - t) ** 2)
        if cfg == "current":
            total = total + mse + plcc_loss(p, t) + 0.3 * hinge_rank(p, t)
        elif cfg in ("mse", "amp"):
            total = total + mse
        elif cfg == "dipiq":
            total = total + mse + ranknet_weighted(p, y)
        elif cfg == "lambda":
            total = total + mse + ranknet_weighted(p, y, extra="gap")
        elif cfg == "margin":
            total = total + mse + margin_hinge(p, y, zscale[c])
        elif cfg == "fidelity":
            total = total + mse + fidelity(p, y, se[:, c], zscale[c])
        elif cfg == "sep_only":
            total = total + ranknet_weighted(p, y, extra="gap")
        elif cfg == "dipiq_only":
            total = total + ranknet_weighted(p, y)
        elif cfg == "sep_mse01":
            total = total + 0.1 * mse + ranknet_weighted(p, y, extra="gap")
        elif cfg == "sep_t02":
            total = total + ranknet_weighted(p, y, extra="gap", temp=0.2)
        elif cfg == "sep_mse01_t02":
            total = total + 0.1 * mse + ranknet_weighted(p, y, extra="gap", temp=0.2)
        elif cfg == "ranknet_plain":
            total = total + ranknet_plain(p, y)
        elif cfg == "ranklist":
            total = total + ranklist(p, y)
        elif cfg == "fidelity_only":
            total = total + fidelity(p, y, se[:, c], zscale[c])
        else:
            raise ValueError(cfg)
    return total


# ---------------------------------------------------------------- metrics
def ranks(x):
    o = sorted(range(len(x)), key=lambda i: x[i]); r = [0.0] * len(x); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def pearson(a, b):
    ma, mb = st.fmean(a), st.fmean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return num / math.sqrt(sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b))


def fit_isotonic(x, y):
    """Pool-adjacent-violators fit; returns a function list -> list (linear between blocks)."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    blocks = []  # [sum_y, count, x_lo, x_hi]
    for i in order:
        blocks.append([y[i], 1, x[i], x[i]])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            s, c, _, hi = blocks.pop()
            blocks[-1][0] += s; blocks[-1][1] += c; blocks[-1][3] = hi
    kx, ky = [], []
    for s, c, lo, hi in blocks:
        kx += [lo, hi]; ky += [s / c, s / c]

    def f(vals):
        out = []
        for v in vals:
            if v <= kx[0]:
                out.append(ky[0]); continue
            if v >= kx[-1]:
                out.append(ky[-1]); continue
            j = bisect.bisect_right(kx, v)
            x0, x1, y0, y1 = kx[j - 1], kx[j], ky[j - 1], ky[j]
            out.append(y0 if x1 == x0 else y0 + (y1 - y0) * (v - x0) / (x1 - x0))
        return out
    return f


def f1_at(cal, y, dim):
    """Album thresholds: aesthetic >= 3.9 (curate), technical <= 3.1 (clean-up)."""
    hit = (lambda v: v >= 3.9) if dim == "aes" else (lambda v: v <= 3.1)
    pp = [hit(v) for v in cal]; py = [hit(v) for v in y]
    tp = sum(a and b for a, b in zip(pp, py))
    prec = tp / max(1, sum(pp)); rec = tp / max(1, sum(py))
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def metrics(pred, y, se, cal_lin, cal_iso, dim):
    """pred, y, se: lists for one score on held-out images; cal_*: list -> 1-5 list."""
    n = len(y)
    out = {"srcc": pearson(ranks(pred), ranks(y))}
    rp, ry = ranks(pred), ranks(y)
    shift = [100 * (a - b) / (n - 1) for a, b in zip(rp, ry)]
    hp = [100 * b / (n - 1) for b in ry]
    out["big_shift"] = sum(abs(s) >= 20 for s in shift) / n
    top = [i for i in range(n) if hp[i] >= 80]; bot = [i for i in range(n) if hp[i] < 20]
    out["buried_raised"] = (sum(shift[i] <= -20 for i in top) + sum(shift[i] >= 20 for i in bot)) / (len(top) + len(bot))
    # clear-pair inversions
    for d in (0.4, 0.8):
        sel = bad = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                g = y[i] - y[j]
                if abs(g) >= d:
                    sel += 1; s = (pred[i] - pred[j]) * g
                    bad += 1 if s < 0 else 0.5 if s == 0 else 0
        out[f"cpir{d}"] = bad / sel
    # separation d' of human top20 vs bottom20 in model score (scale-free)
    gt = [pred[i] for i in top]; gb = [pred[i] for i in bot]
    pooled = math.sqrt((st.pvariance(gt) + st.pvariance(gb)) / 2)
    out["dprime"] = (st.fmean(gt) - st.fmean(gb)) / pooled
    # predicted gap for clearly different pairs relative to near pairs
    far, near = [], []
    for i in range(0, n, 3):
        for j in range(i + 1, n, 3):
            g = abs(y[i] - y[j]); dpv = abs(pred[i] - pred[j])
            (far if g >= 0.8 else near if g < 0.2 else []).append(dpv)
    out["far_over_near"] = st.median(far) / st.median(near)
    cal = cal_lin(pred)
    out["rmse_cal"] = math.sqrt(st.fmean([(a - b) ** 2 for a, b in zip(cal, y)]))
    out["f1_lin"] = f1_at(cal, y, dim)
    iso = cal_iso(pred)
    out["rmse_iso"] = math.sqrt(st.fmean([(a - b) ** 2 for a, b in zip(iso, y)]))
    out["f1_iso"] = f1_at(iso, y, dim)
    out.update(krasula(pred, y, se))
    return out


def auc(pos: torch.Tensor, neg: torch.Tensor) -> float:
    """Mann-Whitney AUC: P(pos > neg) + 0.5 P(tie)."""
    allv = torch.cat([pos, neg])
    r = torch.empty_like(allv)
    order = torch.argsort(allv)
    r[order] = torch.arange(1, len(allv) + 1, dtype=allv.dtype)
    # average ranks for ties
    uniq, inv, cnt = torch.unique(allv, return_inverse=True, return_counts=True)
    sums = torch.zeros_like(uniq).index_add_(0, inv, r)
    r = (sums / cnt)[inv]
    npos, nneg = len(pos), len(neg)
    return float((r[:npos].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def krasula(pred, y, se):
    """Krasula et al. QoMEX 2016 style (as in VMAF AucPerfMetric).

    Pairs with |z| > 1.96, z = dMOS / sqrt(SE_a^2 + SE_b^2), are 'different';
    the rest 'similar'. AUC_DS: |d pred| separates different from similar.
    AUC_BW / C0: among different pairs, signed d pred gets the order right.
    """
    p = torch.tensor(pred, dtype=torch.float64); t = torch.tensor(y, dtype=torch.float64)
    s = torch.tensor(se, dtype=torch.float64)
    iu = torch.triu_indices(len(p), len(p), 1)
    dp = p[iu[0]] - p[iu[1]]; dy = t[iu[0]] - t[iu[1]]
    z = dy / torch.sqrt(s[iu[0]] ** 2 + s[iu[1]] ** 2)
    diff = z.abs() > 1.96
    o = dp[diff] * torch.sign(dy[diff])  # oriented so the human-better image is first
    return {"auc_ds": auc(dp[diff].abs(), dp[~diff].abs()),
            "auc_bw": auc(o, -o),
            "c0": float(((o > 0).double() + 0.5 * (o == 0).double()).mean()),
            "share_diff": float(diff.double().mean())}


# ---------------------------------------------------------------- training
def warmup_cosine(total, warm):
    def f(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    return f


def debiased_labels(tr, shrink=5.0, rounds=5):
    """Additive rater-offset model fitted on the training images' votes only."""
    out = torch.zeros(len(tr), 2)
    for c in range(2):
        img_votes = [list(zip(vote_users[ids[i]], votes[ids[i]][c])) for i in tr]
        m = [st.fmean(v for _, v in xs) for xs in img_votes]
        off = defaultdict(float)
        for _ in range(rounds):
            res = defaultdict(list)
            for xs, mi in zip(img_votes, m):
                for u, v in xs:
                    res[u].append(v - mi)
            off = {u: sum(r) / (len(r) + shrink) for u, r in res.items()}
            m = [st.fmean(v - off[u] for u, v in xs) for xs in img_votes]
        out[:, c] = torch.tensor(m)
    return out


def subsampled_labels(tr, n_votes, rng):
    out = torch.zeros(len(tr), 2)
    for j, i in enumerate(tr):
        pick = rng.sample(range(len(votes[ids[i]][0])), min(n_votes, len(votes[ids[i]][0])))
        out[j] = torch.tensor([st.fmean(votes[ids[i]][c][p] for p in pick) for c in range(2)])
    return out


def ridge_prescore(tr, lam_scale=0.1):
    """2-fold cross-fitted dual ridge on the training images -> one pre-score each."""
    X = X_all[tr]; Y = Y_all[tr]
    Xs = (X - X.mean(0)) / torch.where(X.std(0) > 1e-12, X.std(0), torch.ones(X.shape[1]))
    n = len(tr); half = torch.arange(n) % 2 == 0
    pred = torch.zeros(n, 2)
    for a in (half, ~half):
        b = ~a
        Xa, Ya = Xs[a].double(), Y[a].double()
        K = Xa @ Xa.T
        lam = lam_scale * K.trace() / K.shape[0]
        alpha = torch.linalg.solve(K + lam * torch.eye(K.shape[0], dtype=K.dtype), Ya - Ya.mean(0))
        pred[b] = (Xs[b].double() @ (Xa.T @ alpha) + Ya.mean(0)).float()
    z = (pred - pred.mean(0)) / pred.std(0)
    return z.mean(1)


def stratified_half(tr, rng_seed, bins=10):
    score = ridge_prescore(tr)
    lo, hi = torch.quantile(score, 0.01), torch.quantile(score, 0.99)
    b = ((score.clamp(lo, hi) - lo) / (hi - lo) * bins).long().clamp(max=bins - 1)
    counts = torch.bincount(b, minlength=bins).float()
    w = 1.0 / counts[b]
    g = torch.Generator().manual_seed(rng_seed)
    pick = torch.multinomial(w, len(tr) // 2, replacement=False, generator=g)
    return [tr[i] for i in sorted(pick.tolist())]


def stratified_order(y_used, g):
    """One epoch's index order: round-robin over 5 label strata (mean z of both scores)."""
    s = ((y_used - y_used.mean(0)) / y_used.std(0)).mean(1)
    q = torch.argsort(torch.argsort(s)) * 5 // len(s)
    strata = [torch.nonzero(q == k).flatten() for k in range(5)]
    strata = [st_[torch.randperm(len(st_), generator=g)] for st_ in strata]
    out = []
    for j in range(max(len(x) for x in strata)):
        for x in strata:
            if j < len(x):
                out.append(int(x[j]))
    return torch.tensor(out)


def train_eval(cfg, tr, te, seed, fold=0):
    random.seed(seed); torch.manual_seed(seed)
    cfg, _, data = cfg.partition(":")
    rng = random.Random(1000 * fold + seed)
    tr_full = tr
    ytr_override = None
    if data == "d1":
        ytr_override = debiased_labels(tr)
    elif data == "d3a":
        ytr_override = subsampled_labels(tr, 5, rng)
    elif data == "d3b":
        tr = sorted(rng.sample(tr, len(tr) // 3))
        ytr_override = subsampled_labels(tr, 15, rng)
    elif data == "d4r":
        tr = sorted(rng.sample(tr, len(tr) // 2))
    elif data == "d4s":
        tr = stratified_half(tr, 1000 * fold + seed)
    elif data not in ("", "d2"):
        raise ValueError(data)
    scale = len(tr_full) / len(tr)  # equal number of optimizer steps across variants
    n_epochs = round(EPOCHS * scale)
    eval_at = {round(e * scale): e for e in EVAL_EPOCHS}
    Xtr, Xte = X_all[tr], X_all[te]
    ytr = Y_all[tr] if ytr_override is None else ytr_override
    yte = Y_all[te]
    if fold == 0 and seed == SEEDS[0]:
        print(f"  [{cfg}:{data}] n_train {len(tr)} label sd aes {ytr[:, 0].std():.3f} "
              f"tech {ytr[:, 1].std():.3f} epochs {n_epochs}", flush=True)
    mu, sd = ytr.mean(0), ytr.std(0)
    if cfg == "amp":  # rank-transform targets per score (Gaussianized ranks)
        tz = torch.zeros_like(ytr)
        nd = torch.distributions.Normal(0, 1)
        for c in range(2):
            rk = torch.tensor(ranks(ytr[:, c].tolist()))
            tz[:, c] = nd.icdf((rk + 0.5) / len(rk))
    else:
        tz = (ytr - mu) / sd
    head = Head(Xtr.shape[1], Xtr.mean(0), Xtr.std(0))
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WD)
    steps = Xtr.shape[0] // BATCH
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(steps * n_epochs, int(steps * n_epochs * WARM)))
    g = torch.Generator().manual_seed(seed)
    hist = []
    se_tr = SE_all[tr]
    for ep in range(1, n_epochs + 1):
        head.train()
        order = stratified_order(ytr, g) if data == "d2" else torch.randperm(Xtr.shape[0], generator=g)
        for b in order[: steps * BATCH].split(BATCH):
            loss = batch_loss(cfg, head(Xtr[b]), tz[b], ytr[b], sd, se_tr[b])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step(); sched.step()
        if ep in eval_at:
            head.eval()
            with torch.no_grad():
                ptr = head(Xtr); pte = head(Xte)
            ep_m = {}
            for c, dim in enumerate(("aes", "tech")):
                a_tr = ptr[:, c].tolist(); y_tr = ytr[:, c].tolist()
                # linear calibration fitted on the training fold
                b = pearson(a_tr, y_tr) * st.pstdev(y_tr) / st.pstdev(a_tr)
                a = st.fmean(y_tr) - b * st.fmean(a_tr)
                ep_m[dim] = metrics(pte[:, c].tolist(), yte[:, c].tolist(),
                                    SE_all[te, c].tolist(),
                                    lambda v, a=a, b=b: [a + b * x for x in v],
                                    fit_isotonic(a_tr, y_tr), dim)
            hist.append((eval_at[ep], ep_m))
    return hist


def panel_reference(te, seed):
    random.seed(seed)
    out = {}
    for c, dim in enumerate(("aes", "tech")):
        y = Y_all[te, c].tolist(); se = SE_all[te, c].tolist()
        rep = [a + random.gauss(0, math.sqrt(2) * s) for a, s in zip(y, se)]
        out[dim] = metrics(rep, y, se, lambda v: list(v), lambda v: list(v), dim)
    return out


if MODE == "replicate":
    EVAL_EPOCHS = set(range(1, EPOCHS + 1))
    tr = list(range(N_TRAIN)); te = list(range(N_TRAIN, len(ids)))
    for seed in (1, 2, 3):
        t0 = time.time()
        hist = train_eval("current", tr, te, seed)
        best = max(hist, key=lambda h: (h[1]["aes"]["srcc"] + h[1]["tech"]["srcc"]) / 2)
        last = hist[-1]
        print(f"seed {seed}: best val SRCC mean {(best[1]['aes']['srcc'] + best[1]['tech']['srcc']) / 2:.4f} "
              f"(epoch {best[0]}), epoch 30 {(last[1]['aes']['srcc'] + last[1]['tech']['srcc']) / 2:.4f}, "
              f"{time.time() - t0:.0f}s", flush=True)
elif MODE == "cv":
    EVAL_EPOCHS = {EPOCHS // 3, 2 * EPOCHS // 3, EPOCHS}
    rnd = random.Random(0); perm = list(range(len(ids))); rnd.shuffle(perm)
    folds = [perm[k::5] for k in range(5)]
    results = defaultdict(list)  # (cfg, epoch) -> list of per-run metric dicts
    for k in range(5):
        te = folds[k]; tr = [i for f in folds[:k] + folds[k + 1:] for i in f]
        results[("panel", 0)].append(panel_reference(te, k))
        for cfg in CONFIGS:
            for seed in SEEDS:
                t0 = time.time()
                for ep, m in train_eval(cfg, tr, te, seed, fold=k):
                    m["fold"], m["seed"] = k, seed
                    results[(cfg, ep)].append(m)
                print(f"fold {k} {cfg} seed {seed} {time.time() - t0:.0f}s", flush=True)
    keys = ["srcc", "cpir0.4", "cpir0.8", "big_shift", "buried_raised", "dprime", "far_over_near",
            "auc_ds", "auc_bw", "c0", "rmse_cal", "rmse_iso", "f1_lin", "f1_iso"]
    summary = {}
    for (cfg, ep), runs in sorted(results.items()):
        summary[f"{cfg}@{ep}"] = {dim: {key: (st.fmean(r[dim][key] for r in runs),
                                              st.pstdev([r[dim][key] for r in runs]))
                                        for key in keys} for dim in ("aes", "tech")}
    tag = "-".join(CONFIGS).replace(":", "_")
    out = sys.argv[0].replace(".py", f"_{tag}_e{EPOCHS}_results.json")
    runs_dump = {f"{c}@{e}": r for (c, e), r in results.items()}
    json.dump({"summary": summary, "runs": runs_dump}, open(out, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("wrote", out)
    for dim in ("aes", "tech"):
        print(f"\n== {dim}   (mean over 5 folds x seeds; panel = simulated second 30-person panel)")
        print("config@epoch     " + "  ".join(f"{k:>13s}" for k in keys))
        for name, s in summary.items():
            print(f"{name:16s} " + "  ".join(f"{s[dim][k][0]:7.4f}±{s[dim][k][1]:.3f}" for k in keys))
