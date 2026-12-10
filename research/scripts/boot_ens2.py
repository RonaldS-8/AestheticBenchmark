"""Ensemble replication: head (mean pooling, seed-averaged) + LoRA joint-expectation
readout, z-score average, on one or more held-out sets.

usage: python boot_ens2.py ROOT NAME=PREDS.json:READOUT.jsonl [NAME=...]

Pairs are formed only within a set (each set has its own head model); the pooled
statistic is total correct / total eligible pairs. Bootstrap resamples images
within each set (1,000 reps, paired across scorers).
"""
import json
import os
import statistics as st
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT, SPECS = sys.argv[1], sys.argv[2:]
from attn_compare import mix, zs  # noqa: E402

sys.argv = ["sep_pilot.py", ROOT, "lib"]
import sep_pilot as sp  # noqa: E402

T = lambda v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
SETS = []
for spec in SPECS:
    name, rest = spec.split("=", 1)
    preds_path, ro_path = rest.split(":")
    P = json.load(open(preds_path)); ids = P["ids"]
    ro = {}
    for l in open(ro_path, encoding="utf-8"):
        r = json.loads(l); ro[r["image_id"]] = r
    if set(ids) != set(ro):
        raise SystemExit(f"{name}: ids differ between head preds and readout "
                         f"({len(set(ids) - set(ro))} missing in readout)")
    SETS.append((name, ids, P, ro))


def pair_stats(y, se, scorers, idx):
    yy, ss = y[idx], se[idx]
    dy = yy[:, None] - yy[None, :]
    z = dy / torch.sqrt(ss[:, None] ** 2 + ss[None, :] ** 2 + 1e-12)
    m = torch.triu(torch.ones_like(dy, dtype=torch.bool), 1)
    sig, clr = m & (z.abs() > 1.96), m & (dy.abs() >= 0.8)
    out = {}
    for n, p in scorers.items():
        o = (p[idx][:, None] - p[idx][None, :]) * torch.sign(dy)
        good = (o > 0).double() + 0.5 * (o == 0).double()
        bad = (o < 0).double() + 0.5 * (o == 0).double()
        out[n] = (float(good[sig].sum()), float(sig.sum()), float(bad[clr].sum()), float(clr.sum()))
    return out


for c, key in ((0, "aesthetic"), (1, "technical")):
    data = []
    print(f"===== {key}")
    for name, ids, P, ro in SETS:
        y = T([st.fmean(sp.votes[i][c]) for i in ids])
        se = T([st.stdev(sp.votes[i][c]) / len(sp.votes[i][c]) ** .5 for i in ids])
        lora = [mix(ro[i]["scores"][key]) for i in ids]
        head = [st.fmean(P["preds"][f"mean:{s}"][j][c] for s in (1, 2)) for j in range(len(ids))]
        zh, zl = zs(head), zs(lora)
        sc = {"lora": T(lora), "head": T(head), "ens": T([.5 * a + .5 * b for a, b in zip(zh, zl)])}
        data.append((name, y, se, sc))
        # weight sweep (w on head): SRCC, C0, cpir0.8 on this set
        line = []
        for w in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0):
            p = T([w * a + (1 - w) * b for a, b in zip(zh, zl)])
            s = pair_stats(y, se, {"p": p}, torch.arange(len(ids)))["p"]
            srcc = sp.pearson(sp.ranks(p.tolist()), sp.ranks(y.tolist()))
            line.append(f"w={w:.1f} srcc {srcc:.4f} c0 {s[0] / s[1]:.4f} cpir0.8 {s[2] / s[3]:.4f}")
        print(f"-- {name} weight sweep (w = weight on head; 0 = LoRA only, 1 = head only)")
        print("   " + "\n   ".join(line))
    # point estimates + bootstrap, per set and pooled
    g = torch.Generator().manual_seed(0)
    def agg(idx_list):
        tot = {}
        per = {}
        for (name, y, se, sc), idx in zip(data, idx_list):
            s = pair_stats(y, se, sc, idx)
            per[name] = s
            for n, v in s.items():
                tot[n] = [a + b for a, b in zip(tot.get(n, [0, 0, 0, 0]), v)]
        per["pooled"] = tot
        return {k: {n: (v[0] / v[1], v[2] / v[3]) for n, v in d.items()} for k, d in per.items()}
    base = agg([torch.arange(len(d[1])) for d in data])
    diffs = {}
    for _ in range(1000):
        r = agg([torch.randint(0, len(d[1]), (len(d[1]),), generator=g) for d in data])
        for k, d in r.items():
            for b in ("lora", "head"):
                for j in (0, 1):
                    diffs.setdefault((k, b, j), []).append(d["ens"][j] - d[b][j])
    for k in base:
        b0 = base[k]
        print(f"-- {k}: C0 ens {b0['ens'][0]:.4f} head {b0['head'][0]:.4f} lora {b0['lora'][0]:.4f} | "
              f"cpir0.8 ens {b0['ens'][1]:.4f} head {b0['head'][1]:.4f} lora {b0['lora'][1]:.4f}")
        for b in ("head", "lora"):
            for j, nm in ((0, "C0"), (1, "cpir0.8")):
                v = sorted(diffs[(k, b, j)])
                better = sum((x > 0) if j == 0 else (x < 0) for x in v) / len(v)
                print(f"   ens - {b:4s} {nm:7s} {base[k]['ens'][j] - base[k][b][j]:+.4f} "
                      f"CI95 [{v[25]:+.4f}, {v[974]:+.4f}] P(ens better) {better:.3f}")
