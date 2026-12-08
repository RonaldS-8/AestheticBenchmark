import csv, json, statistics as st, sys, collections, math, random
root = sys.argv[1]
votes = collections.defaultdict(lambda: ([], []))
with open(root + "/data/raw/eva/votes_filtered.csv", encoding="utf-8") as f:
    r = csv.reader(f, delimiter="="); next(r)
    for row in r:
        a, q = votes["photo_%06d" % int(row[0])]
        a.append(1 + 0.4 * float(row[2])); q.append(1 + 4 * (float(row[6]) - 1) / 3)
runs = {
 "lora": root + "/data/runs/prerun-eva/lora/runs/eva-qwen35-4b-lora-r16-eval/predictions.jsonl",
 "tower": root + "/data/runs/prerun-eva/tower_head/runs/qwen35-4b-tower-head-eval/predictions.jsonl"}
def pearson(x, y):
    mx, my = st.fmean(x), st.fmean(y)
    sxy = sum((a-mx)*(b-my) for a, b in zip(x, y))
    return sxy / math.sqrt(sum((a-mx)**2 for a in x) * sum((b-my)**2 for b in y))
def ranks(x):
    o = sorted(range(len(x)), key=lambda i: x[i]); r = [0.0]*len(x); i = 0
    while i < len(o):
        j = i
        while j+1 < len(o) and x[o[j+1]] == x[o[i]]: j += 1
        for k in range(i, j+1): r[o[k]] = (i+j)/2
        i = j+1
    return r
def srcc(x, y): return pearson(ranks(x), ranks(y))
preds = {}
for name, p in runs.items():
    d = {}
    for line in open(p, encoding="utf-8"):
        o = json.loads(line)
        s = o.get("scores") or o
        d[o["image_id"]] = (s["aesthetic"], s["technical"])
    preds[name] = d
ids = sorted(preds["tower"])
print("n", len(ids), "lora distinct aes", len({preds['lora'][i][0] for i in ids}),
      "tech", len({preds['lora'][i][1] for i in ids}))
for dim, k, th, ge in (("aes", 0, 3.9, True), ("tech", 1, 3.1, False)):
    y = [st.fmean(votes[i][k]) for i in ids]
    se2 = [st.variance(votes[i][k]) / len(votes[i][k]) for i in ids]
    rel = 1 - st.fmean(se2) / st.pvariance(y)
    print(f"\n== {dim}: test sd {st.pstdev(y):.3f} mean {st.fmean(y):.3f} "
          f"rmse floor {math.sqrt(st.fmean(se2)):.3f} reliability {rel:.3f} "
          f"sqrt(rel) {math.sqrt(rel):.3f}")
    hit = lambda v: v >= th if ge else v <= th
    yh = [hit(v) for v in y]
    print(f"   human positives {sum(yh)}")
    for name in ("lora", "tower"):
        p = [preds[name][i][k] for i in ids]
        res = [a-b for a, b in zip(p, y)]
        rmse = math.sqrt(st.fmean([e*e for e in res]))
        r2 = 1 - st.fmean([e*e for e in res]) / st.pvariance(y)
        r = pearson(p, y)
        slope = r * st.pstdev(y) / st.pstdev(p)  # OLS human ~ pred
        icpt = st.fmean(y) - slope * st.fmean(p)
        bias = st.fmean(res)
        ph = [hit(v) for v in p]
        tp = sum(a and b for a, b in zip(ph, yh))
        prec = tp / max(1, sum(ph)); rec = tp / max(1, sum(yh))
        # top-k hit: k = human positives
        kk = sum(yh)
        top_p = set(sorted(ids, key=lambda i: preds[name][i][k], reverse=ge)[:kk])
        top_y = set(sorted(ids, key=lambda i: st.fmean(votes[i][k]), reverse=ge)[:kk])
        rd = [abs(a-b) for a, b in zip(ranks(p), ranks(y))]
        print(f"   {name}: SRCC {srcc(p,y):.3f} PLCC {r:.3f} RMSE {rmse:.3f} R2 {r2:.3f} "
              f"bias {bias:+.3f} sdratio {st.pstdev(p)/st.pstdev(y):.2f} "
              f"slope(y~pred) {slope:.2f} icpt {icpt:.2f}")
        print(f"      thr {th}: model pos {sum(ph)} prec {prec:.2f} rec {rec:.2f} | "
              f"top-{kk} overlap {len(top_p & top_y)/kk:.2f} | rank diff med {st.median(rd):.0f}")
        # binned calibration by prediction quintile
        order = sorted(range(len(ids)), key=lambda i: p[i])
        bins = [order[j*len(order)//5:(j+1)*len(order)//5] for j in range(5)]
        print("      quintiles pred->human:", " ".join(
            f"{st.fmean([p[i] for i in b]):.2f}->{st.fmean([y[i] for i in b]):.2f}" for b in bins))
    # human replica simulation: resample votes (bootstrap) -> replica mean
    random.seed(0)
    sims = []
    for _ in range(50):
        rep = [st.fmean(random.choices(votes[i][k], k=len(votes[i][k]))) for i in ids]
        rd = [abs(a-b) for a, b in zip(ranks(rep), ranks(y))]
        sims.append((srcc(rep, y), st.median(rd)))
    print(f"   bootstrap replica vs observed: SRCC {st.fmean([s for s,_ in sims]):.3f} "
          f"rankdiff med {st.fmean([m for _,m in sims]):.1f}")
    # split-half Spearman-Brown
    sh = []
    for _ in range(50):
        h1, h2 = [], []
        for i in ids:
            v = votes[i][k][:]; random.shuffle(v); m = len(v)//2
            h1.append(st.fmean(v[:m])); h2.append(st.fmean(v[m:]))
        sh.append(srcc(h1, h2))
    s = st.fmean(sh)
    print(f"   split-half SRCC {s:.3f}  Spearman-Brown full {2*s/(1+s):.3f}")
