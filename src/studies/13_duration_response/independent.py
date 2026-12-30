from predict import *
from scipy.sparse import diags,csr_matrix
from scipy.sparse.linalg import expm_multiply
def check(task):
    s,n,contour=task
    r=sites[sites.s==s].sort_values('i')[['x','y','z']].to_numpy()
    e=edges[edges.s==s];i=e.i.values;j=e.j.values
    A=2*np.pi*862690/np.linalg.norm(r[i]-r[j],axis=1)**6
    det=(np.bincount(i,A,minlength=n)+np.bincount(j,A,minlength=n))/2
    b=np.arange(1<<n)
    occ=(b[:,None]>>np.arange(n))&1
    D=(occ[:,i]*occ[:,j])@A-occ@det
    C=(occ[:,i]^occ[:,j])@e.w.values/e.w.sum()
    L=csr_matrix((len(b),len(b)),dtype=float)
    for k in range(n):
        idx=b[occ[:,k]==0];L+=csr_matrix((np.ones(len(idx)),(idx+2**k,idx)),shape=L.shape)
    X=L+L.T;Y=1j*(L-L.T)
    w=np.zeros(len(b),complex);w[0]=1.
    w=expm_multiply(-.1j*(diags(D)+2.5*np.pi*Y),w)
    w=expm_multiply(-.15j*(diags(D)+7.85*X),w*np.exp(-.75j*D))
    w*=np.exp(-1.5j*D)
    ans=[];der=[]
    for q in (0,1):
        H=-.105j*(diags(D)+(1-2*q)*7.85*X)
        def run(U):
            S=expm_multiply(H,w)
            y=np.tile(S[:,None],(1,len(U)))
            for t in (U/12,.25-U/6,U/12):
                y=expm_multiply(H,y*np.exp(-1j*D[:,None]*t))
            return y
        u=np.array([0.,.375,1.]);v=run(u)
        for t,score in zip(u,(abs(v)**2).T@C):ans.append((s,n,q,t,score))
        if contour:
            N=40;rad=.65;z=rad*np.exp(2j*np.pi*np.arange(N)/N)
            for center in (0.,.5):
                y=run(z+center)
                h=(y*np.conj(y[:,(-np.arange(N))%N])).T@C
                coeff=np.fft.fft(h)[:9]/N/rad**np.arange(9)
                for k,x in enumerate(coeff):der.append((s,q,center,k,x.real,x.imag))
    return ans,der
if __name__=='__main__':
    for t in ['PLAN','input','theory','prediction','refcode','reference']:verify(t)
    sites=read('sites');edges=read('edges')
    g=read('graphs').drop_duplicates(['n','f'])
    assert len(g)==16
    with Pool(4) as pool:
        out=pool.map(check,[(r.s,r.n,i==0) for i,r in enumerate(g.itertuples())],chunksize=1)
    w=pd.DataFrame(sum([x[0] for x in out],[]),columns='s n q u lab'.split())
    h=pd.DataFrame(sum([x[1] for x in out],[]),columns='s q center order real imag'.split())
    y=w.merge(read('ref').query('a==1 and k==3'),on=['s','n','q','u'],validate='one_to_one')
    y['error']=abs(y.lab-y.truth)
    v=read('response').query('a==1 and k==3')
    h=h.merge(v,on=['s','q','center'],validate='many_to_one')
    h['direct']=[r['c'+str(int(r.order))] for _,r in h.iterrows()]
    h['error']=abs(h.real+1j*h.imag-h.direct)
    print('lab',len(y),y.error.max(),'contour',len(h),h.error.max())
    assert len(y)==96 and len(h)==36 and y.error.max()<1e-10 and h.error.max()<1e-10
    y.to_csv(D/'validation.csv',index=False)
    h[['s','q','center','order','real','imag','direct','error']].to_csv(D/'contour.csv',index=False)
