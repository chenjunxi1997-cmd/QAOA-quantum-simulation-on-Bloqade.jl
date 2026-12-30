"""Independent occupation-basis integration for a fixed subset, from raw files.
No C++ simulator or polynomial propagation used in this check."""
import numpy as np,pandas as pd
from scipy.integrate import solve_ivp
from scipy.sparse import csr_matrix
from multiprocessing import Pool
from design import D,verify,rng
def read(n):return pd.read_csv(D/(n+'.csv'),float_precision='round_trip')
def test(t):
    s,n,q,k,a=t
    sites=read('sites');v=sites[sites.s==s].sort_values('i')
    edges=read('edges');e=edges[edges.s==s];i=e.i.values;j=e.j.values

    xy=v[['x','y','z']].to_numpy()
    pos=xy+.08*rng(s,3,0).normal(size=(n,3))
    pair=lambda x: 2*np.pi*862690/np.linalg.norm(x[i]-x[j],axis=1)**6
    m=pair(xy)
    det=(np.bincount(i,m,minlength=n)+np.bincount(j,m,minlength=n))/2
    b=np.arange(1<<n)
    occ=(b[:,None]>>np.arange(n))&1
    diag=(occ[:,i]*occ[:,j])@pair(pos)-occ@det
    C=(occ[:,i]^occ[:,j])@e.w.values/e.w.sum()
    L=csr_matrix((len(b),len(b)),dtype=float)
    for h in range(n):
        idx=b[occ[:,h]==0];L+=csr_matrix((np.ones(len(idx)),(idx+2**h,idx)),shape=L.shape)
    Y=1j*(L-L.T);X=L+L.T
    def pulse(y,time,h,op=X):
        for dt,tag in [(.05,1),(time-.05,0),(.05,-1)]:
            def rhs(t,state):
                z=1 if tag==0 else (t/dt if tag==1 else 1-t/dt)

                return -1j*(diag*state+h*z*(op@state))
            sol=solve_ivp(rhs,[0,dt],y,method='DOP853',rtol=3e-12,atol=2e-15,t_eval=[dt])
            assert sol.success
            y=sol.y[:,-1]
        return y
    def gap(y,time):return y*np.exp(-1j*diag*time)
    w=np.zeros(len(b),complex);w[0]=1.
    w=pulse(w,.10,2.5*np.pi,Y)
    w=gap(pulse(gap(w,k*.25),.15,7.85),.25+a*(2-k*.25))
    h=7.85*(1-2*q);out=[]

    truth=np.load(D/('truth_%d.npz'%s))['truth']
    for u in range(2):
        y=pulse(w,.105,h)
        for t in (u/12,.25-u/6,u/12):y=pulse(gap(y,t),.105,h)
        val=(abs(y)**2)@C
        target=truth[0,4*u+2*a+q,k-1]
        out.append([s,n,q,k,a,u,val,target,abs(val-target),abs(np.vdot(y,y).real-1)])
    print(s,n,q,flush=True)
    return out
if __name__=='__main__':
    for t in ['PLAN','engine','input','truth']:verify(t)
    jobs=[(v.s,v.n,q,3,1) for v in read('graphs').query("rep==0").itertuples() for q in (0,1)]
    with Pool(2) as pool:
        out=pool.map(test,jobs,chunksize=1)
    o=pd.DataFrame(sum(out,[]),columns='s n q k a u lab target error norm'.split())
    print(len(o),o.error.max(),o.norm.max())
    assert len(o)==40 and o.error.max()<1e-10
    o.to_csv(D/'ode.csv',index=False)
