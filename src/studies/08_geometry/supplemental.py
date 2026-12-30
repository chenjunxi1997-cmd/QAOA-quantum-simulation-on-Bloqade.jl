"""Exploratory after primary results. Do not mix with the primary tests."""
from run import *
import pandas as pd
from collections import defaultdict
verify('TRUTH')
U=pd.read_csv(D/'choices.csv')
Z=U.query('n<=12 and p==5')
def frozenbank(J,W,orig):
    groups=defaultdict(list)
    for i,j in zip(*np.where(np.triu(W)>0)):
        rest=[a for a in np.argsort(-(orig[i]+orig[j]),kind='stable') if a!=i and a!=j]
        ids=tuple(sorted([i,j]+rest[:6]))
        groups[ids].append((i,j))
    bank=object.__new__(Bank)
    bank.items=[]
    for ids,pairs in groups.items():
        w=np.zeros((8,8))
        for i,j in pairs:
            a,b=ids.index(i),ids.index(j);w[a,b]=w[b,a]=W[i,j]
        A=np.ascontiguousarray(J[np.ix_(ids,ids)])
        bank.items.append(lib.create(8,A.ctypes.data,w.ctypes.data))
    return bank,set(groups)
def gaps(y):
    y=y.reshape(-1,8)
    return y[:,:4].max(axis=1)-y[:,4:].max(axis=1)
geo=[];cert=[]
for s,z in Z.groupby('s'):
    J,W,_=setup(s,0)
    Jp,_,_=setup(s,.08)
    fixed,old=frozenbank(Jp,W,J)
    orig,_=frozenbank(J,W,J)
    _,new=frozenbank(Jp,W,Jp)
    a0=z[z.sigma==0].sort_values(['alpha','q'])
    a1=z[z.sigma!=0].sort_values(['alpha','q'])
    h=np.array([params(s,5,k/4,r.alpha,r.q) for r in a0.itertuples() for k in range(1,9)])
    g=gaps(fixed.score(h,2)[:,0])
    assert np.max(abs(gaps(orig.score(h,2)[:,0])-a0.c8_G.to_numpy()))<1e-10
    u0=gaps(orig.score(h,0)[:,0])
    u1=gaps(Bank(Jp,W,8).score(h,0)[:,0])
    for v,w,t,e0,e1 in zip(a0.itertuples(),a1.itertuples(),g,u0,u1):
        geo.append(dict(s=s,alpha=v.alpha,q=v.q,changed=int(old!=new),actual=int(v.G*w.G<0),rebuild=int(v.c8_G*w.c8_G<0),frozen=int(v.c8_G*t<0),G_frozen=t,cluster_exact=int(e0*e1<0),G0_exact8=e0,G1_exact8=e1,G0=v.G,G1=w.G,match=int(v.match_G*w.match_G<0)))
    if z.n.iloc[0]==10:
        for mode in ('a','phi'):
            anchor=a0[a0.alpha==0]
            args=[]
            for v in anchor.itertuples():
                q=v.q+(.01*4/np.pi if mode=='phi' else 0)
                a=.01 if mode=='a' else 0.
                args.extend(params(s,5,k/4,a,q) for k in range(1,9))
            y=gaps(Bank(J,W).score(np.array(args),0)[:,0])
            for v,t in zip(anchor.itertuples(),y):
                radius=getattr(v,'r_'+mode)
                assert radius<=.01 or v.G*t>0
                cert.append(dict(s=s,q=v.q,axis=mode,radius=radius,G=v.G,newG=t,cross=int(v.G*t<0),certified=int(radius>.01)))
save('frozen_geo',geo);save('small_step',cert)
g=pd.DataFrame(geo)
print('graph membership set changed',g.groupby('s').changed.first().sum())
for m in ['rebuild','frozen','cluster_exact','match']:
    print(m,'TP FP FN',sum(g.actual*g[m]),sum((1-g.actual)*g[m]),sum(g.actual*(1-g[m])))
print(pd.DataFrame(cert).groupby('axis')[['cross','certified']].sum())

# Retrospective only. The first substitution requires the full nominal reference.
b=g.G0_exact8-g.G0
dy=g.G1_exact8-g.G0_exact8
for name,flag in [('anchor',g.G0*(g.G0+dy)<0),('exact_change',(g.G0+b)*(g.G1+b)<0)]:
    print(name,'TP FP FN',sum(g.actual*flag),sum((1-g.actual)*flag),sum(g.actual*(~flag)))
print('median absolute baseline error, change error and change',abs(b).median(),abs(dy-(g.G1-g.G0)).median(),abs(g.G1-g.G0).median())
