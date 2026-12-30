"""Post-primary comparisons only. Reproduce the earlier whole-duration cubic
and compute both endpoint B predictions without either reference score."""
from predict import *
from pathlib import Path
out=Path('summary')
def work(args):
    tag,s,n,f,J,W=args
    sim=ct.CDLL('./short.so').short_time
    sim.argtypes=[ct.c_int,ptr,ptr,ptr]
    sim.restype=None
    a=np.full((8,2,2),np.nan)
    sim(n,J.ctypes.data,W.ctypes.data,a.ctypes.data)
    assert np.isfinite(a).all()
    return [[tag,s,n,f,i,q,k+1,a[k,i,q]] for k,i,q in np.ndindex(8,2,2)]
def gap(z):return z[:,:,:,:4].max(3)-z[:,:,:,4:].max(3)
def B(z):return z[:,1,0]-z[:,1,1]-z[:,0,0]+z[:,0,1]
if __name__=='__main__':
    for t in ['PLAN','input','theory','prediction','refcode','reference']:verify(t)
    pred=read('response').query('center==.5').sort_values(['s','a','q','k'])
    y=read('ref').sort_values(['s','a','q','k','u'])
    g=read('graphs').sort_values('s').reset_index(drop=True)
    truth=y.truth.values.reshape(-1,2,2,8,9)
    G=gap(truth)
    with Pool(5) as pool:
        a=pool.map(work,list(panels()),chunksize=1)
    v=pd.DataFrame(sum(a,[]),columns=keys+['cubic']).sort_values(['s','a','q','k'])
    assert (pred[keys].values==v[keys].values).all() and (pred[keys].values==y.iloc[::9][keys].values).all()
    v['change']=(truth[...,8]-truth[...,0]).ravel()
    v['signal']=abs(v.change)
    v['error']=abs(v.cubic-v.change)
    v.to_csv(out/'short.csv',index=False)
    print(v.groupby('panel')[['signal','error']].mean())
    eps=pred.p8_state.values*.5**9
    eps=eps*(1+eps/2)+abs(pred[['p8_h'+str(i) for i in range(9,17)]].values)@(.5**np.arange(9,17))+1e-10
    q=pred[['c'+str(i) for i in range(9)]].values@np.vander([-.5,.5],9,increasing=True).T
    v['M8_change_err']=abs(q[:,1]-q[:,0]-v.change)
    print('M8 delta errors',v.groupby('panel').M8_change_err.mean())
    v.to_csv(out/'short.csv',index=False)
    zz=q.reshape(-1,2,2,8,2);e=eps.reshape(-1,2,2,8,1)
    assert np.all(abs(zz-truth[...,::8])<e)
    gl=(zz-e)[:,:,:,:4].max(3)-(zz+e)[:,:,:,4:].max(3)
    gu=(zz+e)[:,:,:,:4].max(3)-(zz-e)[:,:,:,4:].max(3)
    bb=B(gap(zz))
    bl=gl[:,1,0]-gu[:,1,1]-gu[:,0,0]+gl[:,0,1]
    bu=gu[:,1,0]-gl[:,1,1]-gl[:,0,0]+gu[:,0,1]
    g['lo']=bl[:,0]-bu[:,1];g['hi']=bu[:,0]-bl[:,1]
    g['predicted']=bb[:,0]-bb[:,1]
    g['diff']=B(G)[...,0]-B(G)[...,8]
    g['monotone_grid']=(np.diff(B(G),axis=1)<0).all(1)
    assert (g.lo<=g['diff']).all() and (g.hi>=g['diff']).all()
    print(g.groupby('panel').agg(minlower=('lo','min'),mean=('diff','mean'),monotone=('monotone_grid','sum')))
    g.to_csv(out/'both.csv',index=False)
    rows=[]
    for j in [0,8]:
        for a in range(2):
            h=G[:,a,:,j]
            y=g[['panel','s','n','f']].copy()
            y['u']=j/8;y['a']=a;y['A']=h.mean(1);y['H']=(h[:,0]-h[:,1])/2
            y['absA']=abs(y.A);y['absH']=abs(y.H)
            y['switch']=(h[:,0]>=0)!=(h[:,1]>=0)
            rows.append(y)
    y=pd.concat(rows)
    print(y.groupby(['panel','u','a']).agg(A=('absA','mean'),H=('absH','mean'),switch=('switch','sum')))
    y.to_csv(out/'symmetry.csv',index=False)

