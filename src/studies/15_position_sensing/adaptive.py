"""Two-step dynamic program conditional on the first observation. X panel only."""
from policies import *
N=32768
def work(s):
    g,B=active(*nominal(s)); n=B.shape[1];assert n==12
    V=(B**2).sum((1,2))
    t=B/np.sqrt(V[:,None,None])*np.sqrt(16/17)
    mu=g/SIG/np.sqrt(V)
    p=(t**2).sum(-1)
    w=p[:,:,None]+p[:,None,:];w[:,range(n),range(n)]=0
    prob=risk(abs(mu[:,None,None]),w)
    static=prob.mean(0).min()
    low=prob.min(2).mean(0)
    out=[]
    for i in range(n):
        if low[i]>=static:
            out.append([s,i,static,low[i],0,0.,0.,0.,low[i],prob.mean(0)[i].min()])
            continue
        z=rng(s,90,i).normal(size=(N,3))
        v=1-p[:,i]
        a=abs((mu+z@t[:,i,:].T)/np.sqrt(v))
        q=p[:,np.arange(n)!=i]/v[:,None]
        # Bound componentwise regret by the centered-gap risk difference.
        c=risk(np.zeros((8,1)),q)
        cap=(c-c.min(1,keepdims=True)).mean(0).min()
        T=risk(a[:,:,None],q[None,:,:])
        r=(T-T.min(2,keepdims=True)).mean(1).min(1)
        assert r.min()>=-1e-14 and r.max()<=cap+1e-14
        delta=cap*np.sqrt(np.log(2*240/.01)/(2*N))
        out.append([s,i,static,low[i],N,cap,r.mean(),delta,low[i]+max(0.,r.mean()-delta),min(low[i]+r.mean()+delta,prob.mean(0)[i].min())])
    return out
if __name__=='__main__':
    for t in ['PLAN','engine','input','nominal','policy','selection','adaptive']:verify(t)
    keys=sorted(read('graphs').query("n==12").s)
    with Pool(6) as pool:r=pool.map(work,keys,chunksize=1)
    a=pd.DataFrame(sum(r,[]),columns='s i static relaxed N cap excess radius lower upper'.split())
    y=a.groupby('s')[['static','relaxed','lower','upper']].min()
    print(a.N.sum(),y.mean().to_dict(),flush=True)
    assert np.all(y.lower<=y.upper+1e-13)
    write(a,'adaptive');write(y.reset_index(),'adaptive_min')
