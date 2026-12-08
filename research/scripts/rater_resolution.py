"""Within-rater pairs: how often one rater's order matches the consensus, by consensus gap.

Consensus for each pair leaves the rater out. Ties = rater gave both the same score.
"""
import csv, sys, statistics as st, collections, itertools
sys.stdout.reconfigure(encoding="utf-8")
def analyse(name, votes_by_img, scale_note):
    # votes_by_img: img -> {rater: score (1-5 scale)}
    by_rater = collections.defaultdict(dict)
    sums = {i: (sum(v.values()), len(v)) for i, v in votes_by_img.items()}
    for i, v in votes_by_img.items():
        for r, s in v.items(): by_rater[r][i] = s
    bins = [(0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .6), (.6, .8), (.8, 1.2), (1.2, 9)]
    acc = {b: [0, 0, 0] for b in bins}  # agree, disagree, tie
    for r, d in by_rater.items():
        items = list(d.items())
        for (a, sa), (b, sb) in itertools.combinations(items, 2):
            ca = (sums[a][0] - sa) / (sums[a][1] - 1); cb = (sums[b][0] - sb) / (sums[b][1] - 1)
            g = abs(ca - cb)
            if ca == cb: continue
            for lo, hi in bins:
                if lo <= g < hi:
                    t = acc[(lo, hi)]
                    if sa == sb: t[2] += 1
                    elif (sa - sb) * (ca - cb) > 0: t[0] += 1
                    else: t[1] += 1
    print(f"\n== {name} ({scale_note})")
    print("   consensus gap | pairs | rater agrees | reverses | ties | agree among non-ties")
    for b in bins:
        a, d, t = acc[b]; n = a + d + t
        if n: print(f"   {b[0]:.1f}–{b[1]:.1f}        | {n:7d} | {a/n:.2f} | {d/n:.2f} | {t/n:.2f} | {a/max(1,a+d):.2f}")
votes = collections.defaultdict(dict); tech = collections.defaultdict(dict)
with open(sys.argv[1], encoding="utf-8") as f:
    r = csv.reader(f, delimiter="="); next(r)
    for row in r:
        votes[row[0]][row[1]] = 1 + 0.4 * float(row[2])
        tech[row[0]][row[1]] = 1 + 4 * (float(row[6]) - 1) / 3
analyse("EVA aesthetic", votes, "11 levels")
analyse("EVA technical", tech, "4 levels")
rows = list(csv.DictReader(open(sys.argv[2], encoding="utf-8-sig")))
own = collections.defaultdict(dict)
for x in rows:
    if x["superseded"] == "false" and x["repeat"] == "false": own[x["image_id"]][x["rater"]] = int(x["overall"])
analyse("in-house 12/1 overall", own, "5 levels, ~5 raters/img (consensus = 4 others, noisy)")
