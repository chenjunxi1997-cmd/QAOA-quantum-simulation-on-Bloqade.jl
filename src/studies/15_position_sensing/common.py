from design import *
import pandas as pd
import sys,time
from functools import lru_cache
from multiprocessing import Pool
out=Path('summary')
out.mkdir(exist_ok=True)
def read(x,root=D):return pd.read_csv(root/(x+'.csv'),float_precision='round_trip')
def write(df,name,root=out):df.to_csv(root/(name+'.csv'),index=False)
@lru_cache(None)
def tables():return read('sites'),read('edges'),read('graphs').set_index('s')
def layout(s):
    v,e,g=tables();v=v[v.s==s].sort_values('i');e=e[e.s==s].sort_values(['i','j'])
    x=np.ascontiguousarray(v[['x','y','z']].to_numpy())
    n=len(x);i,j=np.triu_indices(n,1)
    assert np.array_equal(e.i,i) and np.array_equal(e.j,j)
    J=coupling(x);W=np.zeros_like(J);W[i,j]=e.w.values
    assert np.max(abs(J[i,j]-e.J.values))<1e-12
    W=(W+W.T)/W.sum()
    return x,J,W
def rootfile(s):return D/('nominal_%d.npz'%s)
def nominal(s):
    with np.load(rootfile(s)) as f:return f['Q'],f['grad']
def graphs():
    return list(read('graphs').sort_values(['n','s'],ascending=[False,True]).s.astype(int))
def obs(s):
    # Latent fields are created only after subset designs are fixed.
    g=tables()[2].loc[s]
    return np.array([.08*rng(s,3,k).normal(size=(int(g.n),3)) for k in range(int(g.draws))]),np.array([rng(s,4,k).normal(size=(int(g.n),3)) for k in range(int(g.draws))])
def gap(v):return v[...,:4].max(-1)-v[...,4:].max(-1)
def switch(v):return v[...,::2]!=v[...,1::2]
def active(Q,grad):
    r=np.arange(8);I=Q[:,:4].argmax(1);J=Q[:,4:].argmax(1)+4
    return gap(Q),grad[r,I]-grad[r,J]
