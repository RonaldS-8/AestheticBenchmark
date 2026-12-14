import json,glob,math,sys
import numpy as np
import itertools
def ptest(a,b):
    d=np.asarray(a)-np.asarray(b);n=len(d);obs=abs(d.mean())
    S=np.array(list(itertools.product([1,-1],repeat=n)))
    return float((np.abs((S*d).mean(1))>=obs-1e-12).mean())
files=sorted(glob.glob('noisy_K*_ridge-*.json'))
order=['ridge','t_10','t_05','t_eb','t_fix','all','d1','se','base','rs','rsr','rsr_se']
out={}
for f in files:
    d=json.load(open(f));K=d['K'];R=d['runs']
    key=lambda x:(x['fold'],x['seed'])
    def arr(m,s,met): return np.array([x[s][met] for x in sorted(R[m],key=key)])
    print(f"\n### K={K}  runs={len(R['d1'])}")
    print("method   | aesC0  d-vs-d1 win p   | techC0 d-vs-d1 win p   | aes cpir0.8 tech cpir0.8 | aes srcc tech srcc | label_r")
    for m in [o for o in order if o in R]:
        row=[]
        for s in ['aes','tech']:
            a=arr(m,s,'c0');b=arr('d1',s,'c0');dd=a-b
            p=ptest(a,b) if m!='d1' else float('nan')
            row.append(f"{a.mean():.4f} {dd.mean():+.4f} {int((dd>0).sum()):2d} {p:.3f}")
        c=[arr(m,s,'cpir0.8').mean() for s in ['aes','tech']]
        sr=[arr(m,s,'srcc').mean() for s in ['aes','tech']]
        lr=[np.mean([x[s].get('label_r',np.nan) for x in R[m]]) for s in ['aes','tech']]
        print(f"{m:8s} | {row[0]} | {row[1]} | {c[0]:.4f} {c[1]:.4f} | {sr[0]:.4f} {sr[1]:.4f} | {lr[0]:.3f}/{lr[1]:.3f}")
    for a_,b_ in [('ridge','t_10'),('ridge','t_eb'),('t_eb','t_10'),('t_eb','t_fix')]:
        if a_ in R and b_ in R:
            s2=[]
            for s in ['aes','tech']:
                dd=arr(a_,s,'c0')-arr(b_,s,'c0');p=ptest(arr(a_,s,"c0"),arr(b_,s,"c0"))
                s2.append(f"{s} {dd.mean():+.4f} win {int((dd>0).sum())}/{len(dd)} p {p:.3f}")
            print(f"  {a_} vs {b_}: "+' ; '.join(s2))
