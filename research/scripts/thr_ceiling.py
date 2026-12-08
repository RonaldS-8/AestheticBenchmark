import csv, json, statistics as st, sys, collections, random
root = sys.argv[1]
votes = collections.defaultdict(lambda: ([], []))
with open(root + "/data/raw/eva/votes_filtered.csv", encoding="utf-8") as f:
    r = csv.reader(f, delimiter="="); next(r)
    for row in r:
        a, q = votes["photo_%06d" % int(row[0])]
        a.append(1 + 0.4 * float(row[2])); q.append(1 + 4 * (float(row[6]) - 1) / 3)
ids = [json.loads(l)["image_id"] for l in open(root + "/data/runs/prerun-eva/tower_head/runs/qwen35-4b-tower-head-eval/predictions.jsonl", encoding="utf-8")]
random.seed(1)
for k, th, ge in ((0, 3.9, True), (1, 3.1, False)):
    hit = (lambda v: v >= th) if ge else (lambda v: v <= th)
    P, R, F = [], [], []
    for _ in range(200):
        # split each image's votes in half: panel A vs panel B (~16 votes each)
        # then Spearman-Brown is not applicable to thresholds, so also do
        # parametric replica: obs + N(0, SE) twice (30-vote panels)
        a_, b_ = [], []
        for i in ids:
            v = votes[i][k]; m = st.fmean(v); se = st.stdev(v) / len(v) ** .5
            a_.append(hit(random.gauss(m, se))); b_.append(hit(random.gauss(m, se)))
        tp = sum(x and y for x, y in zip(a_, b_))
        P.append(tp / max(1, sum(a_))); R.append(tp / max(1, sum(b_)))
    print(k, th, "panel-vs-panel precision", round(st.fmean(P), 2), "recall", round(st.fmean(R), 2))
