"""Paired image bootstrap on the 407 test images: ensemble vs each single scorer."""
import json, os, sys, statistics as st
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT, PREDS, RO = sys.argv[1:4]
from attn_compare import mix, zs
sys.argv = ["sep_pilot.py", ROOT, "lib"]
import sep_pilot as sp
P = json.load(open(PREDS)); ids = P["ids"]
ro = {json.loads(l)["image_id"]: json.loads(l) for l in open(RO, encoding="utf-8")}
g = torch.Generator().manual_seed(0)
T = lambda v: torch.tensor(v, dtype=torch.float64)
for c, key in ((0, "aesthetic"), (1, "technical")):
    y = T([st.fmean(sp.votes[i][c]) for i in ids])
    se = T([st.stdev(sp.votes[i][c]) / len(sp.votes[i][c]) ** .5 for i in ids])
    lora = [mix(ro[i]["scores"][key]) for i in ids]
    head = [st.fmean(P["preds"][f"mean:{s}"][j][c] for s in (1, 2)) for j in range(len(ids))]
    ens = [0.5 * a + 0.5 * b for a, b in zip(zs(head), zs(lora))]
    C = {"lora": T(lora), "head": T(head), "ens": T(ens)}
    def stat(idx):
        yy, ss = y[idx], se[idx]
        dy = yy[:, None] - yy[None, :]
        z = dy / torch.sqrt(ss[:, None] ** 2 + ss[None, :] ** 2 + 1e-12)
        m = torch.triu(torch.ones_like(dy, dtype=torch.bool), 1)
        sig, clr = m & (z.abs() > 1.96), m & (dy.abs() >= 0.8)
        out = {}
        for n, p in C.items():
            o = (p[idx][:, None] - p[idx][None, :]) * torch.sign(dy)
            out[n] = (float(((o > 0).double() + .5 * (o == 0).double())[sig].mean()),
                      float(((o < 0).double() + .5 * (o == 0).double())[clr].mean()))
        return out
    base = stat(torch.arange(len(ids)))
    D = {(b, k): [] for b in ("lora", "head") for k in (0, 1)}
    for _ in range(1000):
        s = stat(torch.randint(0, len(ids), (len(ids),), generator=g))
        for b in ("lora", "head"):
            for k in (0, 1):
                D[(b, k)].append(s["ens"][k] - s[b][k])
    for (b, k), v in D.items():
        v.sort(); name = ("C0", "cpir0.8")[k]
        better = sum((x > 0) if k == 0 else (x < 0) for x in v) / 1000
        print(f"{key} {name}: ens {base['ens'][k]:.4f} vs {b} {base[b][k]:.4f}  "
              f"diff CI95 [{v[25]:+.4f}, {v[974]:+.4f}]  P(ens better) {better:.3f}")
