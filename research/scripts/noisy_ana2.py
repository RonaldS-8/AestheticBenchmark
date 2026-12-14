import json,glob,itertools
import numpy as np
def ptest(a,b):
    d=np.asarray(a)-np.asarray(b);n=len(d);obs=abs(d.mean())
    S=np.array(list(itertools.product([1,-1],repeat=n)))
    return float((np.abs((S*d).mean(1))>=obs-1e-12).mean())
def load(f):
    d=json.load(open(f));return {m:sorted(r,key=lambda x:(x['fold'],x['seed'])) for m,r in d['runs'].items()}
def arr(R,m,s,met='c0'): return np.array([x[s][met] for x in R[m]])
def line(name,A,B,ma,mb):
    out=[]
    for s in ['aes','tech']:
        a=arr(A,ma,s);b=arr(B,mb,s);d=a-b
        out.append(f"{a.mean():.4f} {d.mean():+.4f} ({int((d>0).sum())}) p{ptest(a,b):.3f}")
    c=[arr(A,ma,s,'cpir0.8').mean() for s in ['aes','tech']]
    print(f"  {name:22s} {out[0]:30s} | {out[1]:30s} | cpir0.8 {c[0]:.4f} {c[1]:.4f}")
print("== A: head variants vs batch-1 refs (same votes, paired)")
for K in ['3','5','all']:
    b1=load(glob.glob(f'noisy_K{K}_ridge-*.json')[0]);A=load(f'noisy_K{K}_lin-mse-wd05-ep3-ep5-ep8.json')
    print(f"K={K}")
    for ref in ['d1','t_eb','ridge']:
        line(f'{ref} (batch1)',b1,b1,ref,'d1')
    for m in ['lin','mse','wd05','ep3','ep5','ep8']:
        line(f'{m} vs d1',A,b1,m,'d1')
    for m in ['lin','ep3','ep5','ep8']:
        line(f'{m} vs t_eb',A,b1,m,'t_eb')
        line(f'{m} vs ridge',A,b1,m,'ridge')
print("\n== B: corrupted raters, vs d1 in same file")
for N in ['bias','careless']:
    for K in ['5','all']:
        R=load(f'noisy_K{K}_{N}_base-d1-rsr-t_eb-ridge-all.json')
        b1=load(glob.glob(f'noisy_K{K}_ridge-*.json')[0])
        print(f"{N} K={K}")
        line('clean d1 (batch1)',b1,b1,'d1','d1'); line('clean t_eb (batch1)',b1,b1,'t_eb','d1')
        for m in ['base','d1','rsr','t_eb','ridge','all']: line(f'{m} vs d1',R,R,m,'d1')
        line('t_eb vs ridge',R,R,'t_eb','ridge'); line('all vs t_eb',R,R,'all','t_eb'); line('rsr vs d1',R,R,'rsr','d1')
        line('d1: corrupt-clean',R,b1,'d1','d1'); line('t_eb: corrupt-clean',R,b1,'t_eb','t_eb')
