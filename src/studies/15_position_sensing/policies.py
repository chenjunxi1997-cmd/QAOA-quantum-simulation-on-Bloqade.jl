from common import *
from scipy.special import owens_t,ndtr
SIG=.08
noise=[.02,0.,.05]
methods=['Risk','Random','Strength','Force','Score','Gap']
@lru_cache(None)
def subsets(n):
    return ((np.arange(1<<n)[:,None]>>np.arange(n))&1).astype(float)
def risk(a,p):
    p=np.clip(p,0.,1.)
    return 2*owens_t(a,np.sqrt(np.divide(1-p,p,out=np.full(p.shape,np.inf),where=p>0)))
def masks_by_weight(x):
    return np.r_[0,np.cumsum(1<<np.argsort(-x,kind='stable'))]
def design(s):
    start=time.process_time()
    Q,G=nominal(s);x,J,W=layout(s);n=len(J)
    g,B=active(Q,G)
    mag=(B**2).sum(2)
    assert np.min(mag.sum(1))>0
    a=abs(g)/SIG/np.sqrt(mag.sum(1))
    v=subsets(n);sizes=v.sum(1).astype(int);p=v@(mag/mag.sum(1)[:,None]).T
    # Guard p=1 for the noiseless full observation against summation drift.
    p[-1]=1.
    dist=np.linalg.norm(x[:,None]-x[None,:],axis=-1);np.fill_diagonal(dist,np.inf)
    plans={k:masks_by_weight(u) for k,u in dict(Strength=J.sum(1),Force=((6*J/dist)**2).sum(1),
        Score=(G**2).sum((0,1,3)),Gap=mag.sum(0)).items()}
    rows=[];gaps=[]
    for h in range(8):
        gaps.append([s,h,g[h],SIG*np.sqrt(mag[h].sum()),a[h],ndtr(-a[h]),np.argmax(mag[h]),mag[h].max()/mag[h].sum()])
    for tau in noise:
        gamma=SIG**2/(SIG**2+tau**2)
        R=risk(a,gamma*p)
        assert np.max(abs(R[0]-ndtr(-a)))<1e-12
        if tau==0:assert R[-1].max()==0.
        e=R.mean(1)
        for k in range(n+1):
            ids=np.flatnonzero(sizes==k)
            lower=R[ids].min(0).mean()
            best=ids[np.argmin(e[ids])]
            for name in methods:
                mask=best if name=='Risk' else (-1 if name=='Random' else plans[name][k])
                if mask>=0:assert sizes[mask]==k
                rows.append([s,n,tau,k,name,mask,e[mask] if mask>=0 else e[ids].mean(),lower])
    return rows,gaps,[s,n,time.process_time()-start]
def choose():
    for t in ['PLAN','engine','input','nominal','policy']:verify(t)
    z=[design(s) for s in graphs()]
    for a,c,name in [(sum([v[0] for v in z],[]),'s n tau k method mask model lower','designs'),
                     (sum([v[1] for v in z],[]),'s h gap sd standardized prior top top_fraction','gaps'),
                     ([v[2] for v in z],'s n cpu','design_time')]:
        write(pd.DataFrame(a,columns=c.split()),name,D)
    lock('selection',[D/(t+'.csv') for t in ('designs','gaps','design_time')])
def classify(Q,G,reading,tau):
    # The matrix product vectorizes independent hypothetical information sets.
    # Row j only uses entries whose bits are set in mask j.
    n=G.shape[2];gamma=SIG**2/(SIG**2+tau**2)
    Z=gamma*np.einsum('hkid,rid->irhk',G,reading,optimize=True)
    s=subsets(n)
    v=(s@Z.reshape(n,-1)).reshape(len(s),len(reading),8,8)
    v+=Q
    r=np.arange(8);I=Q[:,:4].argmax(1);J=4+Q[:,4:].argmax(1)
    # First index wins ties, so short wins ties as well.
    return v.argmax(-1).astype('uint8'),(v[:,:,r,I]>=v[:,:,r,J])
def predict(s):
    t0=time.process_time()
    Q,G=nominal(s)
    d,e=obs(s)
    # Linear reference is used only in diagnostics.
    linear=Q+np.einsum('hkid,rid->rhk',G,d,optimize=True)
    g,B=active(Q,G)
    a=g+np.einsum('hid,rid->rh',B,d)
    cols={'linear':linear,'active_real':a}
    for l,tau in enumerate(noise):
        readings=d+tau*e
        best,act=classify(Q,G,readings,tau)
        cols['best%d'%l]=best
        cols['active%d'%l]=np.packbits(act,axis=2,bitorder='little')
        assert (best[0]==Q.argmax(1)).all()
        if tau==0:
            assert (best[-1]==linear.argmax(2)).all()
            assert np.array_equal(act[-1],a>=0)
        # For each draw, verify direct one-mask recomputation from the selected rows.
        for rep in range(len(d)):
            mask=(s*53+rep*37+l)%(1<<G.shape[2])
            sel=np.flatnonzero(subsets(G.shape[2])[mask])
            val=Q+SIG**2/(SIG**2+tau**2)*np.einsum('hkid,id->hk',G[:,:,sel,:],readings[rep,sel,:])
            assert (best[mask,rep]==val.argmax(1)).all()
    np.savez_compressed(D/('pred_%d.npz'%s),**cols)
    print(s,len(d),round(time.process_time()-t0,3),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='choose':
        choose()
    else:
        for t in ['PLAN','engine','input','nominal','policy','selection']:verify(t)
        with Pool(5) as pool:pool.map(predict,graphs(),chunksize=1)
        lock('predictions',[D/('pred_%d.npz'%s) for s in graphs()])
        print('predictions locked')
