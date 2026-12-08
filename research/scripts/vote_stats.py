import csv, json, statistics as st, sys, collections
votes = collections.defaultdict(lambda: ([], []))
with open(sys.argv[1], encoding="utf-8") as f:
    r = csv.reader(f, delimiter="=")
    head = next(r)
    for row in r:
        a, q = votes[row[0]]
        a.append(float(row[2])); q.append(float(row[6]))
split = json.load(open(sys.argv[2], encoding="utf-8"))
print("split keys", list(split)[:5])
n = [len(v[0]) for v in votes.values()]
print("images", len(votes), "votes/img min/med/max", min(n), st.median(n), max(n))
ah = collections.Counter(); qh = collections.Counter()
for a, q in votes.values():
    ah.update(a); qh.update(q)
print("aes vote hist", sorted(ah.items()))
print("tech vote hist", sorted(qh.items()))
am = [1 + 0.4 * st.fmean(a) for a, q in votes.values()]
qm = [1 + 4 * (st.fmean(q) - 1) / 3 for a, q in votes.values()]
ase = [0.4 * st.stdev(a) / len(a) ** .5 for a, q in votes.values()]
qse = [4 / 3 * st.stdev(q) / len(q) ** .5 for a, q in votes.values()]
for name, m, se in (("aes", am, ase), ("tech", qm, qse)):
    print(name, "mean", round(st.fmean(m), 3), "sd", round(st.pstdev(m), 3),
          "min", round(min(m), 2), "max", round(max(m), 2),
          "SE med", round(st.median(se), 3), "SE p10/p90",
          round(sorted(se)[len(se)//10], 3), round(sorted(se)[9*len(se)//10], 3),
          "reliability", round(1 - st.fmean([s*s for s in se]) / st.pvariance(m), 3))
for th, name, m in ((3.9, "aes>=3.9", am), (3.1, "tech<=3.1", qm)):
    k = sum(1 for x in m if (x >= th if name.startswith("aes") else x <= th))
    print(name, k, round(k / len(m), 3))
# per-vote within-image sd on 1-5 scale
print("aes within sd med", round(st.median([0.4*st.pstdev(a) for a,q in votes.values()]),3),
      "tech within sd med", round(st.median([4/3*st.pstdev(q) for a,q in votes.values()]),3))
# correlation of aes and tech means
import math
ma, mq = st.fmean(am), st.fmean(qm)
c = sum((x-ma)*(y-mq) for x,y in zip(am,qm))/math.sqrt(sum((x-ma)**2 for x in am)*sum((y-mq)**2 for y in qm))
print("corr aes-tech means", round(c,3))
