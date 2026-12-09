"""Paired comparison of attn_pilot CV results, and test-set ensembles.

usage:
  python attn_compare.py cv attn_pilot_cv_mean-attn-attn_mean_results.json
  python attn_compare.py ens ROOT attn_test_preds_mean-attn-attn_mean.json readout.jsonl
"""
import json
import math
import os
import statistics as st
import sys
from collections import defaultdict

KEYS = ["srcc", "c0", "auc_bw", "auc_ds", "cpir0.4", "cpir0.8", "buried_raised",
        "dprime", "rmse_cal", "f1_lin", "f1_iso"]


def cv(path):
    runs = json.load(open(path))["runs"]
    by = {cfg: {(m["fold"], m["seed"]): m for m in ms} for cfg, ms in runs.items()}
    cfgs = list(by)
    for dim in ("aes", "tech"):
        print(f"== {dim} (mean over {len(by[cfgs[0]])} fold x seed runs)")
        print("%-14s" % "metric" + "".join("%11s" % c for c in cfgs))
        for k in KEYS:
            print("%-14s" % k + "".join(
                "%11.4f" % st.fmean(m[dim][k] for m in by[c].values()) for c in cfgs))
        for c in cfgs[1:]:
            common = sorted(set(by["mean"]) & set(by[c]))
            for k in ("srcc", "c0", "cpir0.8", "buried_raised"):
                d = [by[c][x][dim][k] - by["mean"][x][dim][k] for x in common]
                # average seeds within a fold first: folds are the independent units
                f = defaultdict(list)
                for x, v in zip(common, d):
                    f[x[0]].append(v)
                fd = [st.fmean(v) for v in f.values()]
                se = st.stdev(fd) / math.sqrt(len(fd)) if len(fd) > 1 else float("nan")
                wins = sum(v > 0 for v in fd)
                print(f"  {c} - mean  {k:13s} {st.fmean(fd):+.4f} (se {se:.4f}, "
                      f"folds >0: {wins}/{len(fd)})")


def zs(v):
    m, s = st.fmean(v), st.pstdev(v)
    return [(x - m) / s for x in v]


def mix(sc):
    g = sc["int_greedy"]; pi = {int(k): v for k, v in sc["p_int"].items()}
    z = sum(pi.values())
    ed = sum(int(d) * q for d, q in sc["p_dec"].items()) / sum(sc["p_dec"].values())
    tot = pi.get(g, 0) * (g + 0.1 * ed)
    for k, v in pi.items():
        if k != g:
            tot += v * (k + (0.9 if k < g else 0.0))
    return tot / z


if __name__ == "__main__":
    if sys.argv[1] == "cv":
        cv(sys.argv[2])
    else:
        root, preds_path, readout_path = sys.argv[2:5]
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        sys.argv = ["sep_pilot.py", root, "lib"]
        import sep_pilot as sp
        P = json.load(open(preds_path))
        ids = P["ids"]
        ro = {json.loads(l)["image_id"]: json.loads(l) for l in open(readout_path, encoding="utf-8")}
        if set(ids) != set(ro):
            raise SystemExit("test ids differ between head preds and readout")
        for c, (dim, key) in enumerate((("aes", "aesthetic"), ("tech", "technical"))):
            y = [st.fmean(sp.votes[i][c]) for i in ids]
            se = [st.stdev(sp.votes[i][c]) / len(sp.votes[i][c]) ** .5 for i in ids]
            lora = [mix(ro[i]["scores"][key]) for i in ids]
            cands = {"lora_mix": lora}
            for cfg in ("mean", "attn", "attn_mean"):
                seeds = [k for k in P["preds"] if k.split(":")[0] == cfg]
                if not seeds:
                    continue
                avg = [st.fmean(P["preds"][k][j][c] for k in seeds) for j in range(len(ids))]
                cands[cfg] = avg
                for w in (0.5,):
                    cands[f"{cfg}+lora"] = [w * a + (1 - w) * b for a, b in zip(zs(avg), zs(lora))]
            ident = lambda v: list(v)
            print(f"== {dim} test 407 (heads: seed-averaged; ensembles: z-score average)")
            print("%-16s" % "pred" + "".join("%9s" % k for k in ("srcc", "c0", "auc_bw", "cpir0.4",
                                                                  "cpir0.8", "bur_rai", "dprime")))
            for name, p in cands.items():
                m = sp.metrics(p, y, se, ident, ident, dim)
                print("%-16s" % name + "".join("%9.4f" % m[k] for k in (
                    "srcc", "c0", "auc_bw", "cpir0.4", "cpir0.8", "buried_raised", "dprime")))
            print("  error corr (rank residuals) head vs lora:", end="")
            ry = sp.ranks(y)
            for cfg in ("mean", "attn", "attn_mean"):
                if cfg in cands:
                    a = [p - q for p, q in zip(sp.ranks(cands[cfg]), ry)]
                    b = [p - q for p, q in zip(sp.ranks(lora), ry)]
                    print(f" {cfg} {sp.pearson(a, b):.3f}", end="")
            print()
