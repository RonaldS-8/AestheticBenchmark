import csv, statistics as st, sys, collections
rows = []
with open(sys.argv[1], encoding="utf-8") as f:
    r = csv.reader(f, delimiter="="); next(r)
    for row in r:
        rows.append((row[0], row[1], 1 + 0.4 * float(row[2]), 1 + 4 * (float(row[6]) - 1) / 3))
users = collections.Counter(u for _, u, _, _ in rows)
print("users", len(users), "votes/user median", st.median(users.values()),
      "users with >=20 votes", sum(1 for v in users.values() if v >= 20))
for k in (2, 3):
    img = collections.defaultdict(list)
    for i, u, a, q in rows: img[i].append((u, (a, q)[k - 2]))
    m = {i: st.fmean(v for _, v in xs) for i, xs in img.items()}
    # 5 rounds of alternating user offset estimation (additive model)
    off = collections.defaultdict(float)
    for _ in range(5):
        res = collections.defaultdict(list)
        for i, xs in img.items():
            for u, v in xs: res[u].append(v - m[i])
        off = {u: (st.fmean(r) * len(r) / (len(r) + 5)) for u, r in res.items()}  # shrunk
        m = {i: st.fmean(v - off[u] for u, v in xs) for i, xs in img.items()}
    def rel(adj):
        means, se2 = [], []
        for i, xs in img.items():
            v = [x - (off[u] if adj else 0) for u, x in xs]
            means.append(st.fmean(v)); se2.append(st.variance(v) / len(v))
        return 1 - st.fmean(se2) / st.pvariance(means), st.median([s ** .5 for s in se2])
    print(("aes", "tech")[k - 2], "reliability raw %.3f (SE %.3f)" % rel(False),
          "user-offset corrected %.3f (SE %.3f)" % rel(True),
          "offset sd %.3f" % st.pstdev(off.values()))
