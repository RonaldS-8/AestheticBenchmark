"""Paired comparison (same fold and seed) between named configs at one epoch.

usage: python3 paired_any.py EPOCH "A|B" ["A|B" ...] -- result.json [...]
"""
import json, statistics as st, math, sys
args = sys.argv[1:]
cut = args.index("--")
epoch, pairs, files = args[0], args[1:cut], args[cut + 1:]
runs = {}
for f in files:
    runs.update(json.load(open(f))["runs"])
keys = ["srcc", "c0", "auc_ds", "cpir0.4", "cpir0.8", "buried_raised", "big_shift", "rmse_cal"]
lower = {"cpir0.4", "cpir0.8", "buried_raised", "big_shift", "rmse_cal"}
def get(name, dim, key):
    return {(r["fold"], r["seed"]): r[dim][key] for r in runs[f"{name}@{epoch}"]}
for dim in ("aes", "tech"):
    print(f"\n===== {dim} @ epoch {epoch}: means")
    names = sorted({n for p in pairs for n in p.split("|")})
    for n in names:
        print(f"{n:16s}" + " ".join(f"{k}={st.fmean(get(n, dim, k).values()):.4f}" for k in keys))
    print(f"--- {dim}: paired A - B  mean (t, A better in x/10)")
    for p in pairs:
        a, b = p.split("|")
        row = []
        for k in keys:
            x, y = get(a, dim, k), get(b, dim, k)
            d = [x[i] - y[i] for i in x]
            m, s = st.fmean(d), st.stdev(d)
            t = m / (s / math.sqrt(len(d))) if s > 0 else float("inf")
            w = sum((v < 0) if k in lower else (v > 0) for v in d)
            row.append(f"{k}={m:+.4f}(t{t:+.1f},{w})")
        print(f"{a} vs {b}: " + " ".join(row))
