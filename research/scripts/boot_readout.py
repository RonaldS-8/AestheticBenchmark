"""Paired image bootstrap: greedy vs mix readout, C0 and cpir0.8."""
import json, sys, os
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT, READOUT = sys.argv[1], sys.argv[2]
sys.argv = ["sep_pilot.py", ROOT, "lib"]
import sep_pilot as sp
import statistics as st
def mix(sc):
    """Joint expectation: greedy-int branch uses its decimal dist; other ints are
    approximated by the boundary value nearest the greedy branch (k.9 below, k.0 above)."""
    g = sc["int_greedy"]; pi = {int(k): v for k, v in sc["p_int"].items()}
    z = sum(pi.values())
    ed = sum(int(d) * q for d, q in sc["p_dec"].items()) / sum(sc["p_dec"].values())
    tot = pi.get(g, 0) * (g + 0.1 * ed)
    for k, v in pi.items():
        if k != g:
            tot += v * (k + (0.9 if k < g else 0.0))
    return tot / z



rows = [json.loads(l) for l in open(READOUT, encoding="utf-8")]
ids = [r["image_id"] for r in rows]
g = torch.Generator().manual_seed(0)
for c, key in ((0, "aesthetic"), (1, "technical")):
    y = torch.tensor([st.fmean(sp.votes[i][c]) for i in ids], dtype=torch.float64)
    se = torch.tensor([st.stdev(sp.votes[i][c]) / len(sp.votes[i][c]) ** .5 for i in ids], dtype=torch.float64)
    A = torch.tensor([r["scores"][key]["greedy"] for r in rows], dtype=torch.float64)
    B = torch.tensor([mix(r["scores"][key]) for r in rows], dtype=torch.float64)
    def stats(idx):
        yy, ss = y[idx], se[idx]
        dy = yy[:, None] - yy[None, :]
        z = dy / torch.sqrt(ss[:, None] ** 2 + ss[None, :] ** 2 + 1e-12)
        mask = torch.triu(torch.ones_like(dy, dtype=torch.bool), 1)
        sig = mask & (z.abs() > 1.96); clr = mask & (dy.abs() >= 0.8)
        out = []
        for p in (A[idx], B[idx]):
            o = (p[:, None] - p[None, :]) * torch.sign(dy)
            c0 = ((o > 0).double() + 0.5 * (o == 0).double())[sig].mean()
            cp = ((o < 0).double() + 0.5 * (o == 0).double())[clr].mean()
            out.append((float(c0), float(cp)))
        return out
    base = stats(torch.arange(len(ids)))
    d0, d1 = [], []
    for _ in range(1000):
        idx = torch.randint(0, len(ids), (len(ids),), generator=g)
        (a0, a1), (b0, b1) = stats(idx)
        d0.append(b0 - a0); d1.append(b1 - a1)
    d0.sort(); d1.sort()
    print(key, "C0 greedy %.4f mix %.4f  diff CI95 [%.4f, %.4f] P(mix<=greedy)=%.3f" % (
        base[0][0], base[1][0], d0[25], d0[974], sum(x <= 0 for x in d0) / 1000))
    print(key, "cpir0.8 greedy %.4f mix %.4f  diff CI95 [%.4f, %.4f] P(mix>=greedy)=%.3f" % (
        base[0][1], base[1][1], d1[25], d1[974], sum(x >= 0 for x in d1) / 1000))
