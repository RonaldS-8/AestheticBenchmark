"""Per-image signed rank shift (model percentile - human percentile), both directions."""
import csv, json, statistics as st, sys, collections, random, math
root = sys.argv[1]
votes = collections.defaultdict(lambda: ([], []))
with open(root + "/data/raw/eva/votes_filtered.csv", encoding="utf-8") as f:
    r = csv.reader(f, delimiter="="); next(r)
    for row in r:
        a, q = votes["photo_%06d" % int(row[0])]
        a.append(1 + 0.4 * float(row[2])); q.append(1 + 4 * (float(row[6]) - 1) / 3)
base = root + "/data/runs/prerun-eva/"
P = {}
for name, path in (("lora", "lora/runs/eva-qwen35-4b-lora-r16-eval/predictions.jsonl"),
                   ("tower", "tower_head/runs/qwen35-4b-tower-head-eval/predictions.jsonl"),
                   ("convnext", "cnn_head/runs/convnext-t-ft-eval/predictions.jsonl")):
    P[name] = {}
    for line in open(base + path, encoding="utf-8"):
        o = json.loads(line); s = o.get("scores") or o
        P[name][o["image_id"]] = (s["aesthetic"], s["technical"])
ids = sorted(P["tower"]); n = len(ids)
def pct(score):  # average-rank percentile in [0, 100], high = good
    o = sorted(ids, key=lambda i: score[i]); r = {}; i = 0
    while i < n:
        j = i
        while j + 1 < n and score[o[j + 1]] == score[o[i]]: j += 1
        for t in range(i, j + 1): r[o[t]] = 100 * ((i + j) / 2) / (n - 1)
        i = j + 1
    return r
random.seed(0)
for k, dim in ((0, "aes"), (1, "tech")):
    y = {i: st.fmean(votes[i][k]) for i in ids}
    se = {i: st.stdev(votes[i][k]) / len(votes[i][k]) ** .5 for i in ids}
    hp = pct(y)
    tier = {i: ("top20" if hp[i] >= 80 else "bot20" if hp[i] < 20 else "mid") for i in ids}
    scores = {"lora": {i: P["lora"][i][k] for i in ids},
              "tower": {i: P["tower"][i][k] for i in ids},
              "ens3": {i: st.fmean(P[m][i][k] for m in P) for i in ids}}
    reps = [{i: y[i] + random.gauss(0, math.sqrt(2) * se[i]) for i in ids} for _ in range(50)]
    print(f"\n== {dim}")
    print("   who      | |shift| med | up>=20 down>=20 | up>=30 down>=30 | top20: mean shift, down>=20 | bot20: mean shift, up>=20 | mid: up>=20 down>=20")
    def stats(sc):
        mp = pct(sc); d = {i: mp[i] - hp[i] for i in ids}
        f = lambda c: sum(1 for i in ids if c(i)) / n
        g = lambda t, c: sum(1 for i in ids if tier[i] == t and c(i)) / sum(1 for i in ids if tier[i] == t)
        m = lambda t: st.fmean(d[i] for i in ids if tier[i] == t)
        return (st.median(abs(v) for v in d.values()), f(lambda i: d[i] >= 20), f(lambda i: d[i] <= -20),
                f(lambda i: d[i] >= 30), f(lambda i: d[i] <= -30), m("top20"), g("top20", lambda i: d[i] <= -20),
                m("bot20"), g("bot20", lambda i: d[i] >= 20), g("mid", lambda i: d[i] >= 20), g("mid", lambda i: d[i] <= -20))
    rows = [(nm, stats(sc)) for nm, sc in scores.items()]
    pan = [stats(rp) for rp in reps]
    rows.append(("panel", tuple(st.fmean(p[j] for p in pan) for j in range(11))))
    for nm, s in rows:
        print(f"   {nm:8s} | {s[0]:5.1f} | {s[1]:.3f} {s[2]:.3f} | {s[3]:.3f} {s[4]:.3f} | {s[5]:+5.1f} {s[6]:.3f} | {s[7]:+5.1f} {s[8]:.3f} | {s[9]:.3f} {s[10]:.3f}")
    # product view: human-good / human-bad images and where the model puts them
    th_good = 3.9
    good = [i for i in ids if y[i] >= th_good]
    for nm in ("lora", "tower"):
        mp = pct(scores[nm])
        print(f"   {nm}: human≥3.9 ({len(good)}) placed below model median: {sum(mp[i] < 50 for i in good)}, below 70th pct: {sum(mp[i] < 70 for i in good)}")
        hb = [i for i in ids if hp[i] < 50]
        print(f"   {nm}: human-bottom-half images placed in model top 15%: {sum(mp[i] >= 85 for i in hb)} / {len(hb)}")
    pb = [ (sum(pct(rp)[i] < 50 for i in good), sum(pct(rp)[i] >= 85 for i in ids if hp[i] < 50)) for rp in reps[:20]]
    print(f"   panel: human≥3.9 below median {st.fmean(a for a,_ in pb):.1f}; bottom-half into top15% {st.fmean(b for _,b in pb):.1f}")
