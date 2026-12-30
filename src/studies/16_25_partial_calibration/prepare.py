from engine import *
import policies as pl
def panel(p):
    return [s for s in graphs() if tables()[2].loc[s].panel in p]
def nfile(s):
    return D/f'design_{s}.npz'
def plan(s):
    x,j,w=layout(s);n=len(j)
    t0=time.process_time()
    strength=pl.masks_by_weight(j.sum(1))
    elapsed=time.process_time()-t0
    v=dict(Strength=strength,tstrength=elapsed)
    if tables()[2].loc[s].panel=='M':
        info=gradients(s)
        pl.noise=[.02]
        z,_,c=pl.design(s)
        v.update(dict(grad_info=info,topt=c[2]))
        for m in ['Risk','Score','Gap','Force']:
            v[m]=np.array([a[5] for a in z if a[4]==m])
        print('grad',s,n,round(info[2],4),flush=True)
    np.savez(nfile(s),**v)
def masks(s):
    return dict(np.load(nfile(s)))
def measured(s,m,draw,mode='base'):
    n=int(tables()[2].loc[s].n)
    idx=np.flatnonzero((int(m)>>np.arange(n))&1)
    # Construct only the selected readings. No true displacement is returned.
    pos=.08*rng(s,3,draw).normal(size=(n,3))[idx]
    y=pos+.02*rng(s,4,draw).normal(size=(n,3))[idx]
    if mode!='base':
        y+=.08*rng(s,31,draw).normal(size=3)
        if mode=='adjust':
            y-=y.sum(0)/(len(y)+17/16)
    a=np.zeros((n,3));a[idx]=(16/17)*y
    return a
if __name__=='__main__':
    for t in ['PLAN','input','prep']:verify(t)
    group=sys.argv[1]
    ids=panel(group)
    with Pool(int(sys.argv[2])) as pool:
        pool.map(plan,ids,chunksize=1)
    lock('masks'+group,[nfile(s) for s in ids]+([rootfile(s) for s in ids] if group=='M' else []))
    print(len(ids),'masks locked')
