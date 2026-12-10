"""Attention pooling vs mean pooling on Qwen3.5-4B tower features (CPU).

Reuses sep_pilot.py (imported in "lib" mode) for labels, rater debiasing (d1),
the sep_only loss, metrics and calibration, so numbers are comparable with the
earlier rounds. Features come from grid_extract.py shards: exact per-level
means (the repo's features, recomputed here in fp32 on CPU) and a 6x6 grid
per level.

Heads (all trained with sep_only on debiased labels, 15 epochs, batch 16,
AdamW 3e-4 / wd 0.05, warmup-cosine, clip 1.0):
  mean       standardize means -> MLP (the repo head on the new features)
  attn       per level: LayerNorm -> Linear(d_l, 256) + 2-D position
             embedding; one learned query per level, 4-head attention over
             the 36 grid cells; concat 5 x 256 -> MLP
  attn_mean  attn and mean branches concatenated

usage: python -I attn_pilot.py ROOT GRID_DIR cv|test CONFIG...
  cv:   5-fold CV on train+val (3,663), 2 seeds, paired by fold and seed
  test: train on all 3,663, evaluate once on the 407 test images, 2 seeds
  val:  train on the 3,256 train images, evaluate on the 407 val images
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

ROOT, GRID_DIR, MODE = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
CONFIGS = sys.argv[4:]
sys.argv = ["sep_pilot.py", ROOT, "lib"]
sys.path.insert(0, str(Path(__file__).parent))
import sep_pilot as sp  # noqa: E402

torch.set_num_threads(int(os.environ.get("PILOT_THREADS", "8")))
EPOCHS, BATCH, LR, WD, WARM = 15, 16, 3e-4, 0.05, 0.05
SEEDS = (1, 2)
LEVELS = (1024, 1024, 1024, 1024, 2560)
D = 256

# ---------------------------------------------------------------- features
shards = sorted(GRID_DIR.glob("shard_*.pt"))
ids, means, grids = [], [], []
for s in shards:
    d = torch.load(s, map_location="cpu", weights_only=True)
    ids += d["image_ids"]; means.append(d["means"]); grids.append(d["grids"])
MEANS = torch.cat(means).float()
GRIDS = torch.cat(grids)  # fp16 [N, 36, 6656]
print(f"{len(ids)} images, grids {tuple(GRIDS.shape)} {GRIDS.dtype}", flush=True)
n_trval = len(sp.ids)
if ids[:n_trval] != list(sp.ids):
    raise SystemExit("grid shard order differs from the repo feature cache")
test_ids = ids[n_trval:]
Y_test = torch.tensor([[st.fmean(sp.votes[i][0]), st.fmean(sp.votes[i][1])] for i in test_ids])
SE_test = torch.tensor([[st.stdev(sp.votes[i][k]) / len(sp.votes[i][k]) ** .5 for k in (0, 1)]
                        for i in test_ids])
# parity: new CPU fp32 means vs the repo's cached GPU bf16 features
cos = nn.functional.cosine_similarity(MEANS[:n_trval], sp.X_all, dim=1)
print(f"parity with repo cache: cosine min {cos.min():.4f} median {cos.median():.4f}", flush=True)


# ---------------------------------------------------------------- heads
class MeanHead(nn.Module):
    def __init__(self, mean_mu, mean_sd):
        super().__init__()
        self.register_buffer("mu", mean_mu); self.register_buffer("sd", mean_sd)
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(6656, 256), nn.GELU(), nn.Dropout(0.1),
                                                 nn.Linear(256, 1)) for _ in range(2))

    def forward(self, mean, grid):
        x = (mean - self.mu) / self.sd
        return torch.cat([h(x) for h in self.heads], 1)


class AttnHead(nn.Module):
    def __init__(self, mean_mu, mean_sd, with_mean: bool):
        super().__init__()
        self.with_mean = with_mean
        self.norms = nn.ModuleList(nn.LayerNorm(d) for d in LEVELS)
        self.projs = nn.ModuleList(nn.Linear(d, D) for d in LEVELS)
        self.pos = nn.Parameter(torch.zeros(len(LEVELS), 36, D))
        self.query = nn.Parameter(torch.randn(len(LEVELS), 1, D) * 0.02)
        self.attn = nn.MultiheadAttention(D, 4, dropout=0.1, batch_first=True)
        width = len(LEVELS) * D
        if with_mean:
            self.register_buffer("mu", mean_mu); self.register_buffer("sd", mean_sd)
            self.mean_proj = nn.Sequential(nn.Linear(6656, D), nn.GELU())
            width += D
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(width, 256), nn.GELU(), nn.Dropout(0.1),
                                                 nn.Linear(256, 1)) for _ in range(2))

    def forward(self, mean, grid):
        b = grid.shape[0]
        parts, start = [], 0
        for l, d in enumerate(LEVELS):
            x = self.projs[l](self.norms[l](grid[:, :, start:start + d])) + self.pos[l]
            start += d
            o, _ = self.attn(self.query[l].expand(b, 1, D), x, x, need_weights=False)
            parts.append(o[:, 0])
        if self.with_mean:
            parts.append(self.mean_proj((mean - self.mu) / self.sd))
        z = torch.cat(parts, 1)
        return torch.cat([h(z) for h in self.heads], 1)


def build(cfg, tr_rows):
    mu = MEANS[tr_rows].mean(0)
    sd = MEANS[tr_rows].std(0)
    sd = torch.where(sd > 1e-12, sd, torch.ones_like(sd))
    if cfg == "mean":
        return MeanHead(mu, sd)
    if cfg in ("attn", "attn_mean"):
        return AttnHead(mu, sd, cfg == "attn_mean")
    raise ValueError(cfg)


# ---------------------------------------------------------------- train / eval
def predict(model, rows):
    model.eval()
    out = []
    with torch.no_grad():
        for b in torch.tensor(rows).split(256):
            out.append(model(MEANS[b], GRIDS[b].float()))
    return torch.cat(out)


def run(cfg, tr, te_rows, y_te, se_te, seed):
    """tr: indices into the train+val block; te_rows: rows of MEANS/GRIDS."""
    random.seed(seed); torch.manual_seed(seed)
    ytr = sp.debiased_labels(tr)  # d1, fitted on the training images only
    model = build(cfg, tr)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    steps = len(tr) // BATCH
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, sp.warmup_cosine(steps * EPOCHS, int(steps * EPOCHS * WARM)))
    g = torch.Generator().manual_seed(seed)
    tr_t = torch.tensor(tr)
    for _ in range(EPOCHS):
        model.train()
        order = torch.randperm(len(tr), generator=g)
        for b in order[: steps * BATCH].split(BATCH):
            rows = tr_t[b]
            pred = model(MEANS[rows], GRIDS[rows].float())
            loss = sp.batch_loss("sep_only", pred, torch.zeros_like(ytr[b]), ytr[b], None, None)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
    ptr = predict(model, tr); pte = predict(model, te_rows)
    res = {}
    for c, dim in enumerate(("aes", "tech")):
        a_tr = ptr[:, c].tolist(); y_tr = ytr[:, c].tolist()
        bb = sp.pearson(a_tr, y_tr) * st.pstdev(y_tr) / st.pstdev(a_tr)
        aa = st.fmean(y_tr) - bb * st.fmean(a_tr)
        res[dim] = sp.metrics(pte[:, c].tolist(), y_te[:, c].tolist(), se_te[:, c].tolist(),
                              lambda v, a=aa, b=bb: [a + b * x for x in v],
                              sp.fit_isotonic(a_tr, y_tr), dim)
    return res, pte


results = defaultdict(list)
if MODE == "cv":
    rnd = random.Random(0); perm = list(range(n_trval)); rnd.shuffle(perm)
    folds = [perm[k::5] for k in range(5)]  # same folds as sep_pilot
    for k in range(5):
        te = folds[k]; tr = [i for f in folds[:k] + folds[k + 1:] for i in f]
        for cfg in CONFIGS:
            for seed in SEEDS:
                t0 = time.time()
                m, _ = run(cfg, tr, te, sp.Y_all[te], sp.SE_all[te], seed)
                m["fold"], m["seed"] = k, seed
                results[cfg].append(m)
                print(f"fold {k} {cfg} seed {seed} aes srcc {m['aes']['srcc']:.4f} "
                      f"tech {m['tech']['srcc']:.4f} {time.time() - t0:.0f}s", flush=True)
elif MODE == "test":
    tr = list(range(n_trval)); te_rows = list(range(n_trval, len(ids)))
    preds = {}
    for cfg in CONFIGS:
        for seed in SEEDS:
            m, pte = run(cfg, tr, te_rows, Y_test, SE_test, seed)
            m["fold"], m["seed"] = -1, seed
            results[cfg].append(m)
            preds[f"{cfg}:{seed}"] = pte.tolist()
            print(f"test {cfg} seed {seed} aes srcc {m['aes']['srcc']:.4f} c0 {m['aes']['c0']:.4f} "
                  f"tech srcc {m['tech']['srcc']:.4f} c0 {m['tech']['c0']:.4f}", flush=True)
    json.dump({"ids": test_ids, "preds": preds}, open(f"attn_test_preds_{'-'.join(CONFIGS)}.json", "w"))
elif MODE == "val":
    # official split: train on the 3,256 train images, predict the 407 val images
    # (the LoRA adapter saw the same train split; val is held out from both)
    tr = list(range(sp.N_TRAIN)); te_rows = list(range(sp.N_TRAIN, n_trval))
    preds = {}
    for cfg in CONFIGS:
        for seed in SEEDS:
            m, pte = run(cfg, tr, te_rows, sp.Y_all[te_rows], sp.SE_all[te_rows], seed)
            m["fold"], m["seed"] = -2, seed
            results[cfg].append(m)
            preds[f"{cfg}:{seed}"] = pte.tolist()
            print(f"val {cfg} seed {seed} aes srcc {m['aes']['srcc']:.4f} c0 {m['aes']['c0']:.4f} "
                  f"tech srcc {m['tech']['srcc']:.4f} c0 {m['tech']['c0']:.4f}", flush=True)
    json.dump({"ids": ids[sp.N_TRAIN:n_trval], "preds": preds},
              open(f"attn_val_preds_{'-'.join(CONFIGS)}.json", "w"))
out = f"attn_pilot_{MODE}_{'-'.join(CONFIGS)}_results.json"
json.dump({"runs": results}, open(out, "w"))
print("wrote", out, flush=True)
