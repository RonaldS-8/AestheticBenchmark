"""Paired comparison of round-2 pilot runs (same fold and seed) vs MSE-only."""
import json, statistics as st, math, sys
runs = {}
for f in sys.argv[1:]:
    runs.update(json.load(open(f))["runs"])
keys = ["srcc", "cpir0.4", "cpir0.8", "buried_raised", "big_shift", "dprime", "auc_ds", "auc_bw", "c0", "rmse_cal"]
lower = {"cpir0.4", "cpir0.8", "buried_raised", "big_shift", "rmse_cal"}
CFGS = ("mse", "dipiq_only", "sep_only", "sep_mse01")
def get(name, dim, key):
    return {(r["fold"], r["seed"]): r[dim][key] for r in runs[name]}
def paired(a, b, dim, k):
    x = get(a, dim, k); y = get(b, dim, k)
    d = [x[i] - y[i] for i in x]
    m = st.fmean(d); s = st.stdev(d)
    t = m / (s / math.sqrt(len(d))) if s > 0 else float("inf")
    wins = sum((v < 0) if k in lower else (v > 0) for v in d)
    return f"{k}={m:+.4f}(t{t:+.1f},{wins})"
for dim in ("aes", "tech"):
    print(f"\n===== {dim}: means by epoch")
    for cfg in CFGS:
        for ep in (10, 20, 30):
            n = f"{cfg}@{ep}"
            print(f"{n:15s}" + " ".join(f"{k}={st.fmean(get(n, dim, k).values()):.4f}" for k in keys))
    print(f"\n----- {dim}: paired diff vs mse at same epoch (mean, t, wins/10)")
    for cfg in CFGS[1:]:
        for ep in (10, 20, 30):
            print(f"{cfg}@{ep:<6d}" + " ".join(paired(f"{cfg}@{ep}", f"mse@{ep}", dim, k) for k in keys))
    best = {c: max((10, 20, 30), key=lambda e: st.fmean(get(f"{c}@{e}", dim, "srcc").values())) for c in CFGS}
    print(f"\n----- {dim}: own best epoch vs mse best epoch; best = {best}")
    for cfg in CFGS[1:]:
        print(f"{cfg:12s}" + " ".join(paired(f"{cfg}@{best[cfg]}", f"mse@{best['mse']}", dim, k) for k in keys))
