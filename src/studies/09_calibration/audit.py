"""Recompute primary classifications and finite-shot selections without the vectorized policy code."""
import numpy as np,pandas as pd
from pathlib import Path
D=Path('data')
def read(k):return pd.read_csv(D/(k+'.csv'))
def gap(x):return max(x[:4])-max(x[4:])
keys=['s','d','a','q','k']
t=pd.concat([read('anchor'),read('shift')]).merge(read('proxy'),on=keys,validate='one_to_one')
t=t[t.n_x<=12].sort_values(keys)
sets={(s,d,a,q):v[['Q','local','match']].values.T for (s,d,a,q),v in t.groupby(keys[:-1])}
n=np.zeros((3,4),int)
for (s,d,a,q),v in sets.items():
    if d==0:continue
    g,l,f=map(gap,v);G,L,F=map(gap,sets[s,0,a,q])
    for i,(b,y) in enumerate([(L,l),(G,G+l-L),(G,G+f-F)]):
        n[i,2*int((G>=0)!=(g>=0))+int((b>=0)!=(y>=0))]+=1
print('TN FP FN TP',n)
assert (n[:,3]==[25,62,92]).all() and (n[:,1]==[105,67,2]).all() and (n.sum(1)==1920).all()
P=read('stress');u=np.load(D/'samples.npy',allow_pickle=False)
slices={(s,d,q):x.sort_values('k').index.values for (s,d,q),x in P.groupby(['s','d','q'])}
truth=P.noisy.values
picks=pd.read_csv(D/'decisions.csv.gz').query("m==4096 and noise=='noisy' and method in ['cal_local','cal_match','fresh']")
duration=1.17+.25*np.arange(1,9)
for r in picks.itertuples():
    a=slices[r.s,0,r.q];b=slices[r.s,r.d,r.q]
    if r.method=='fresh':
        win=1+u[b,1,1,r.rep,0].argmax()
        cost=duration.sum()*2048
    else:
        j={'cal_local':1,'cal_match':2}[r.method]
        estimate=u[a,1,1,r.rep,1]+(sets[r.s,r.d,0.,r.q][j]-sets[r.s,0,0.,r.q][j])
        candidates=sorted(sorted(range(8),key=lambda k:-estimate[k])[:2])
        win=1+max(candidates,key=lambda k:u[b[k],1,1,r.rep,1])
        cost=duration.sum()*1024+sum(duration[candidates])*4096
    assert win==r.pick and abs(cost-r.pulse)<1e-8 and r.shots==16384
    assert abs(r.regret-(truth[b].max()-truth[b[win-1]]))<1e-12
print(len(picks),'finite-shot choices, costs and losses verified')
c=read('capped');w=c[c.method!='fresh'];base=w.method.isin(['cal_local','cal_match','reuse2'])
assert np.allclose((w['first']+w['second'])*.25*w.mcheck+2.34*w.mcheck+base*1024*duration.sum(),w.pulse,rtol=0,atol=1e-7)
assert np.all((base*8192+2*w.mcheck)==w.shots)
assert c.pulse.max()<=37601.28 and c.shots.max()<=16384
print('verified both ceilings,',len(c),'rows')
