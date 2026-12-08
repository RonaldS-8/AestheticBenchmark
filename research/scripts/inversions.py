"""Good-vs-bad inversions: model vs another human panel, on the eval split."""
import csv, json, statistics as st, sys, collections, random, math, itertools
root = sys.argv[1]
votes = collections.defaultdict(lambda: ([], []))
with open(root + "/data/raw/eva/votes_filtered.csv", encoding="utf-8") as f:
    r = csv.reader(f, delimiter="="); next(r)
    for row in r:
        a, q = votes["photo_%06d" % int(row[0])]
        a.append(1 + 0.4 * float(row[2])); q.append(1 + 4 * (float(row[6]) - 1) / 3)
base = root + "/data/runs/prerun-eva/"
runs = {"lora": base + "lora/runs/eva-qwen35-4b-lora-r16-eval/predictions.jsonl",
        "tower": base + "tower_head/runs/qwen35-4b-tower-head-eval/predictions.jsonl"}
preds = {}
for name, p in runs.items():
    d = {}
    for line in open(p, encoding="utf-8"):
        o = json.loads(line); s = o.get("scores") or o
        d[o["image_id"]] = (s["aesthetic"], s["technical"])
    preds[name] = d
ids = sorted(preds["tower"])
random.seed(0)
R = 100
for k, dim in ((0, "aes"), (1, "tech")):
    y = {i: st.fmean(votes[i][k]) for i in ids}
    se = {i: st.stdev(votes[i][k]) / len(votes[i][k]) ** .5 for i in ids}
    pairs = list(itertools.combinations(ids, 2))
    # replicas: another 30-person panel relative to observed ~ obs + N(0, 2 SE^2)
    reps = [{i: y[i] + random.gauss(0, math.sqrt(2) * se[i]) for i in ids} for _ in range(R)]
    print(f"\n== {dim}  (pairs {len(pairs)})")
    print("   |Δ人工| ≥ d : share | inversions: lora / tower / tie-lora | another panel")
    for d in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        sel = [(a, b) for a, b in pairs if abs(y[a] - y[b]) >= d and y[a] != y[b]]
        def inv(pr):
            bad = ties = 0
            for a, b in sel:
                s = (pr[a] - pr[b]) * (y[a] - y[b])
                bad += s < 0; ties += s == 0
            return bad / len(sel), ties / len(sel)
        il, tl = inv({i: preds["lora"][i][k] for i in ids})
        it, _ = inv({i: preds["tower"][i][k] for i in ids})
        ip = st.fmean(inv(rp)[0] for rp in reps[:20])
        print(f"   d={d:.1f}: {len(sel)/len(pairs):.3f} | {il:.4f} / {it:.4f} / {tl:.3f} | {ip:.4f}")
    # tier view: human quintiles vs model quintiles
    def tiers(score):
        o = sorted(ids, key=lambda i: score[i]); n = len(o)
        return {i: min(4, r * 5 // n) for r, i in enumerate(o)}
    ht = tiers(y)
    for name in ("lora", "tower", "panel"):
        if name == "panel":
            mats = []
            for rp in reps[:50]:
                mt = tiers(rp); mats.append(mt)
        else:
            sc = {i: preds[name][i][k] + 1e-9 * random.random() for i in ids}
            mats = [tiers(sc)]
        far = st.fmean(sum(abs(ht[i] - mt[i]) >= 2 for i in ids) / len(ids) for mt in mats)
        top_low = st.fmean(sum(ht[i] == 4 and mt[i] <= 1 for i in ids) for mt in mats)
        low_top = st.fmean(sum(ht[i] == 0 and mt[i] >= 3 for i in ids) for mt in mats)
        exact = st.fmean(sum(ht[i] == mt[i] for i in ids) / len(ids) for mt in mats)
        adj = st.fmean(sum(abs(ht[i] - mt[i]) <= 1 for i in ids) / len(ids) for mt in mats)
        print(f"   quintile {name:5s}: same {exact:.2f}  within±1 {adj:.2f}  off≥2 {far:.3f}"
              f"  top20%→bottom40% {top_low:.1f}  bottom20%→top40% {low_top:.1f}")
    # threshold-based good/bad separation (product thresholds)
    if k == 0:
        good = [i for i in ids if y[i] >= 3.9]; bad = [i for i in ids if y[i] <= 3.0]
    else:
        good = [i for i in ids if y[i] >= 3.9]; bad = [i for i in ids if y[i] <= 3.1]
    for name in ("lora", "tower"):
        sc = {i: preds[name][i][k] for i in ids}
        tot = len(good) * len(bad)
        auc = sum((sc[g] > sc[b]) + 0.5 * (sc[g] == sc[b]) for g in good for b in bad) / tot
        print(f"   good({len(good)}) vs bad({len(bad)}) AUC {name}: {auc:.4f}")
    aucp = st.fmean(sum((rp[g] > rp[b]) for g in good for b in bad) / (len(good) * len(bad)) for rp in reps[:50])
    print(f"   good vs bad AUC another panel: {aucp:.4f}")
    # worst offenders for tower: largest |rank diff| images and their human/model scores
    sc = {i: preds["tower"][i][k] for i in ids}
    res = sorted(ids, key=lambda i: abs(sc[i] - y[i]), reverse=True)[:5]
    print("   tower largest abs errors:", ", ".join(f"{i}: 人 {y[i]:.2f}±{se[i]:.2f} 模 {sc[i]:.2f}" for i in res))
    errs = [abs(sc[i] - y[i]) for i in ids]
    zs = [abs(sc[i] - y[i]) / se[i] for i in ids]
    print(f"   tower |err|>0.4: {sum(e>0.4 for e in errs)}, >0.5: {sum(e>0.5 for e in errs)}; |err|/SE>3: {sum(z>3 for z in zs)}")
