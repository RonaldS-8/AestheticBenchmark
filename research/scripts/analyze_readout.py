"""Compare LoRA greedy vs expectation readout on the 407 EVA test images.

usage: python analyze_readout.py ROOT readout.jsonl official_predictions.jsonl
"""
import json
import math
import random
import statistics as st
import sys

ROOT, READOUT, OFFICIAL = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
sys.argv = ["sep_pilot.py", ROOT, "lib"]
import sep_pilot as sp  # noqa: E402

rows = [json.loads(l) for l in open(READOUT, encoding="utf-8")]
off = {}
for l in open(OFFICIAL, encoding="utf-8"):
    r = json.loads(l)
    off[r["image_id"]] = r["scores"]
ids = [r["image_id"] for r in rows]
DIMS = (("aes", "aesthetic", 0), ("tech", "technical", 1))


def human(i, c):
    v = sp.votes[i][c]
    return st.fmean(v), st.stdev(v) / len(v) ** 0.5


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


def crossfit(pred, y, kind, k=5, seed=0):
    """k-fold cross-fitted calibration on the test set itself (no train preds)."""
    idx = list(range(len(y)))
    random.Random(seed).shuffle(idx)
    out = [0.0] * len(y)
    for f in range(k):
        te = idx[f::k]
        tr = [i for i in idx if i not in set(te)]
        xs = [pred[i] for i in tr]; ys = [y[i] for i in tr]
        if kind == "lin":
            mx, my = st.fmean(xs), st.fmean(ys)
            b = sum((a - mx) * (c - my) for a, c in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)
            g = lambda v, b=b, mx=mx, my=my: [my + b * (u - mx) for u in v]
        else:
            g = sp.fit_isotonic(xs, ys)
        cal = g([pred[i] for i in te])
        for i, c in zip(te, cal):
            out[i] = c
    return out


res = {}
for dim, key, c in DIMS:
    y = [human(i, c)[0] for i in ids]
    se = [human(i, c)[1] for i in ids]
    variants = {
        "greedy": [r["scores"][key]["greedy"] for r in rows],
        "expect": [r["scores"][key]["expect"] for r in rows],
        "official": [off[i][key] for i in ids],
        "cond": [r["scores"][key]["int_greedy"] + 0.1 * sum(int(d) * q for d, q in r["scores"][key]["p_dec"].items()) / sum(r["scores"][key]["p_dec"].values()) for r in rows],
        "mix": [mix(r["scores"][key]) for r in rows],
    }
    res[dim] = {}
    for name, p in variants.items():
        lin = crossfit(p, y, "lin"); iso = crossfit(p, y, "iso")
        m = sp.metrics(p, y, se, lambda v, lin=lin: lin, lambda v, iso=iso: iso, dim)
        m["rmse_raw"] = math.sqrt(st.fmean([(a - b) ** 2 for a, b in zip(p, y)]))
        m["f1_raw"] = sp.f1_at(p, y, dim)
        m["n_unique"] = len(set(round(v, 4) for v in p))
        m["plcc"] = sp.pearson(p, y)
        res[dim][name] = m
    agree = sum(abs(a - b) < 1e-9 for a, b in zip(variants["greedy"], variants["official"]))
    res[dim]["greedy_vs_official_exact"] = agree / len(ids)
    res[dim]["greedy_vs_official_maxdiff"] = max(
        abs(a - b) for a, b in zip(variants["greedy"], variants["official"]))
    pm = [r["scores"][key]["p_int"] for r in rows]
    res[dim]["mean_top_int_prob"] = st.fmean(max(d.values()) for d in pm)
    res[dim]["panel"] = st.fmean(
        [sp.metrics([a + random.Random(s * 1000 + j).gauss(0, math.sqrt(2) * e)
                     for j, (a, e) in enumerate(zip(y, se))], y, se,
                    lambda v: list(v), lambda v: list(v), dim)["c0"] for s in range(3)])

keys = ["srcc", "plcc", "c0", "auc_bw", "auc_ds", "cpir0.4", "cpir0.8", "buried_raised",
        "dprime", "far_over_near", "n_unique", "rmse_raw", "rmse_cal", "rmse_iso",
        "f1_raw", "f1_lin", "f1_iso"]
for dim in ("aes", "tech"):
    print(f"== {dim}  greedy==official {res[dim]['greedy_vs_official_exact']:.3f}"
          f" maxdiff {res[dim]['greedy_vs_official_maxdiff']:.2f}"
          f"  mean top-int prob {res[dim]['mean_top_int_prob']:.3f}"
          f"  panel C0 {res[dim]['panel']:.3f}")
    print("%-14s" % "metric" + "".join("%10s" % n for n in ("greedy", "expect", "cond", "mix", "official")))
    for k in keys:
        print("%-14s" % k + "".join("%10.4f" % res[dim][n][k] for n in ("greedy", "expect", "cond", "mix", "official")))
json.dump(res, open("readout_analysis.json", "w"), indent=1)
