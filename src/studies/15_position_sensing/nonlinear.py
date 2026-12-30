from engine import *
from policies import subsets,methods,SIG
def task(s):
    x,j,w=layout(s);n=len(x);assert n==10
    q,g=nominal(s);tau=.02;root=SIG**2/(SIG**2+tau**2)
    plans=read('designs').query('s==@s and tau==.02 and k==5').set_index('method')
    records=[];start=time.process_time()
    for rep in range(6):
        prior=SIG*rng(s,11,rep).normal(size=x.shape)
        measured=prior+tau*rng(s,12,rep).normal(size=x.shape)
        shift=SIG*rng(s,14,rep).normal(size=3)
        p0={}
        predictions=[]
        for name in ['None',*methods,'All']:
            if name=='None':mask=0
            elif name=='All':mask=2**n-1
            elif name=='Random':mask=int((1<<rng(s,13,rep).permutation(n)[:5]).sum())
            else:mask=int(plans.loc[name,'mask'])
            sel=np.flatnonzero(subsets(n)[mask]);k=len(sel)
            assert k==5 or name in ('None','All')
            def linear(y):return q+np.einsum('hkid,id->hk',g[:,:,sel,:],root*y)
            y=measured[sel]
            bad=y+shift
            rigid=SIG**2*bad.sum(0)/(SIG**2+tau**2+k*SIG**2)
            X=x.copy();X[sel]+=root*y
            if mask not in p0:p0[mask]=ref(X,j,w)[0]
            vals=[linear(y),p0[mask],linear(bad),linear(bad-rigid)]
            predictions.append([name,mask,vals])
        # Every imputed prediction has been computed before evaluating this field.
        target=ref(x+prior,j,w)[0]
        if rep==0:assert abs(coupling(x+prior)-coupling(x+prior+shift)).max()<1e-12
        for name,mask,vals in predictions:
            for est,v in zip(['linear','plug','translated','corrected'],vals):
                ghat=gap(v);gt=gap(target)
                loss=target.max(1)-target[np.arange(8),v.argmax(1)]
                records.append([s,rep,name,mask,est,abs(v-target).mean(),((ghat>=0)!=(gt>=0)).mean(),(switch(ghat>=0)!=switch(gt>=0)).mean(),(v.argmax(1)!=target.argmax(1)).mean(),loss.mean()])
    print(s,round(time.process_time()-start,3),flush=True)
    return records
if __name__=='__main__':
    for t in ['PLAN','engine','input','nominal','policy','selection','secondary']:verify(t)
    with Pool(int(sys.argv[1])) as pool:
        out=pool.map(task,read('graphs').query("n==10").s.tolist(),chunksize=1)
    a=pd.DataFrame(sum(out,[]),columns='s rep method mask estimator mae error sw_err peak_err loss'.split())
    assert len(a)==50*6*8*4
    write(a,'nonlinear',D)
    lock('nonlinear',[D/'nonlinear.csv'])
