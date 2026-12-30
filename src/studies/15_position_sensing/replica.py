from engine import *
from policies import subsets,SIG
def task(s):
    t0=time.process_time();x,j,w=layout(s);n=len(x)
    q,g=nominal(s);tau=.02;sh=SIG**2/(SIG**2+tau**2)
    small=2 if n==10 else 3
    r=plans[(plans.s==s)&(plans.tau==tau)].set_index(['method','k'])
    rows=[];hist=[];dr=0.
    ds,eps=obs(s)
    for rep,(d,e) in enumerate(zip(ds,eps)):
        y=d+tau*e
        xhat={0:q}
        names=['Zero','Small','Risk','Random','Strength','Gap','Score','All']
        pred=[];twin={}
        for name in names:
            if name=='Zero':mask=0
            elif name=='All':mask=2**n-1
            elif name=='Small':mask=int(r.loc[('Risk',small),'mask'])
            elif name=='Random':mask=int((1<<rng(s,13,rep).permutation(n)[:n//2]).sum())
            else:mask=int(r.loc[(name,n//2),'mask'])
            sel=np.flatnonzero(subsets(n)[mask]);k=len(sel)
            assert k==dict(Zero=0,All=n,Small=small).get(name,n//2)
            v=np.zeros_like(x);v[sel]=sh*y[sel]
            lin=q+np.einsum('hkid,id->hk',g,v)
            if mask not in xhat:
                xhat[mask],z=ref(x+v,j,w)
                dr=max(dr,z)
            pred.append((name,k,mask,lin,xhat[mask]))
        # Second latent draw conditional on selected observations only for Risk masks.
        for name,k,mask,_,_ in pred[1:3]:
            sel=np.flatnonzero(subsets(n)[mask])
            v=SIG*rng(s,25+k,rep).normal(size=x.shape)
            v[sel]=sh*y[sel]+np.sqrt(1-sh)*v[sel]
            twin[name],z=ref(x+v,j,w);dr=max(dr,z)
        T,z=ref(x+d,j,w);dr=max(dr,z)
        gold=T.argmax(1);true=gold<4
        stack=[T,twin['Small'],twin['Risk']]
        for name,k,mask,lin,plug in pred:
            mismatch=((twin[name].argmax(1)<4)!=true).mean() if name in twin else np.nan
            for est,h in [('linear',lin),('plug',plug)]:
                idx=h.argmax(1);sector=idx<4
                loss=T.max(1)-T[np.arange(8),idx]
                rows.append([s,n,rep,name,k,mask,est,(sector!=true).mean(),(switch(sector)!=switch(true)).mean(),(idx!=gold).mean(),loss.mean(),abs(h-T).mean(),mismatch])
                stack.append(h)
        hist.append(stack)
    np.savez_compressed(D/('check_%d.npz'%s),values=np.array(hist))
    print(s,n,round(time.process_time()-t0,3),dr,flush=True)
    return rows
if __name__=='__main__':
    for t in ['input','nominal','selection']:verify(t)
    plans=read('designs')
    with Pool(int(sys.argv[1])) as pool:
        out=pool.map(task,graphs(),chunksize=1)
    v=pd.DataFrame(sum(out,[]),columns='s n rep method k mask estimator error sw_err peak_err loss mae disagreement'.split())
    assert len(v)==50*8*8*2
    write(v,'replica',D)
    lock('results',[D/'replica.csv']+[D/('check_%d.npz'%s) for s in graphs()])
