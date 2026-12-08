"""How concentrated are clear-pair inversions on a few images?"""
import csv, json, statistics as st, sys, collections, itertools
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
for name, path in runs.items():
    p = {}
    for line in open(path, encoding="utf-8"):
        o = json.loads(line); s = o.get("scores") or o
        p[o["image_id"]] = (s["aesthetic"], s["technical"])
    ids = sorted(p)
    for k, dim in ((0, "aes"), (1, "tech")):
        y = {i: st.fmean(votes[i][k]) for i in ids}
        cnt = collections.Counter(); tot = 0
        for a, b in itertools.combinations(ids, 2):
            if abs(y[a] - y[b]) >= 0.4 and (p[a][k] - p[b][k]) * (y[a] - y[b]) < 0:
                cnt[a] += 1; cnt[b] += 1; tot += 1
        top = cnt.most_common()
        def share(n): return sum(c for _, c in top[:n]) / (2 * tot) * 2 if tot else 0
        # pair counted on both ends; share of pairs touching top-n images (upper bound)
        def touch(n):
            s = {i for i, _ in top[:n]}; t = 0
            for a, b in itertools.combinations(ids, 2):
                if abs(y[a] - y[b]) >= 0.4 and (p[a][k] - p[b][k]) * (y[a] - y[b]) < 0 and (a in s or b in s):
                    t += 1
            return t / tot
        err = {i: p[i][k] - y[i] for i in ids}
        print(f"{name} {dim}: clear-pair inversions {tot}, images involved {len(cnt)}; "
              f"pairs touching top-10 imgs {touch(10):.2f}, top-20 {touch(20):.2f}, top-41(10%) {touch(41):.2f}")
        over = [i for i, _ in top[:20]]
        print("   top-20 offenders: mean |err| %.2f vs all %.2f; over-predicted %d / under %d; human mean of them %.2f" % (
            st.fmean(abs(err[i]) for i in over), st.fmean(abs(e) for e in err.values()),
            sum(err[i] > 0 for i in over), sum(err[i] < 0 for i in over), st.fmean(y[i] for i in over)))
