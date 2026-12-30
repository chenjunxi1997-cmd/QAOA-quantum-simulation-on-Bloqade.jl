"""Independent occupation-basis integration for a fixed subset, from raw files.
No C++ simulator or polynomial propagation used in this check."""
import numpy as np,pandas as pd
from scipy.integrate import solve_ivp
from scipy.sparse import csr_matrix
from multiprocessing import Pool
from design import D,verify
def read(n):return pd.read_csv(D/(n+'.csv'),float_precision='round_trip')
def test(t):
    s,n,case,q,k,a=t
    sites=read('sites');v=sites[sites.s==s].sort_values('i')
    edges=read('edges');e=edges[edges.s==s];i=e.i.values;j=e.j.values
    ng=read('graphs')
    xy=v[['x','y','z']].to_numpy()
    pos=xy+v[['dx','dy','dz']].to_numpy() if case[-1] in 'JP' else xy
    pair=lambda x: 2*np.pi*862690/np.linalg.norm(x[i]-x[j],axis=1)**6
    m=pair(xy)
    det=(np.bincount(i,m,minlength=n)+np.bincount(j,m,minlength=n))/2
    if case[-1] in 'JD': det+=v.det.values
    gain=1+(ng[ng.s==s].amp.iloc[0] if case[-1] in 'JA' else 0)
    b=np.arange(1<<n)
    occ=(b[:,None]>>np.arange(n))&1
    diag=(occ[:,i]*occ[:,j])@pair(pos)-occ@det
    C=(occ[:,i]^occ[:,j])@e.w.values/e.w.sum()
    L=csr_matrix((len(b),len(b)),dtype=float)
    for h in range(n):
        idx=b[occ[:,h]==0];L+=csr_matrix((np.ones(len(idx)),(idx+2**h,idx)),shape=L.shape)
    Y=1j*(L-L.T);X=L+L.T
    def pulse(y,time,h,op=X):
        for dt,tag in ([(time,0)] if case[0]=='R' else [(.05,1),(time-.05,0),(.05,-1)]):
            def rhs(t,state):
                z=1 if tag==0 else (t/dt if tag==1 else 1-t/dt)
                if case[0]=='S':z=z*z*(3-2*z)
                return -1j*(diag*state+h*gain*z*(op@state))
            sol=solve_ivp(rhs,[0,dt],y,method='DOP853',rtol=3e-12,atol=2e-15,t_eval=[dt])
            assert sol.success
            y=sol.y[:,-1]
        return y
    def gap(y,time):return y*np.exp(-1j*diag*time)
    w=np.zeros(len(b),complex);w[0]=1.
    w=pulse(w,.10,2.5*np.pi,Y)
    w=gap(pulse(gap(w,k*.25),.15,7.85),.25+a*(2-k*.25))
    h=7.85*(1-2*q);out=[]
    for name in ['Z','F','T','P','mid']:
        if name in ['Z','F','mid']:
            u=dict(Z=0,F=1,mid=.5)[name]
            y=pulse(w,.105,h)
            for t in (u/12,.25-u/6,u/12):y=pulse(gap(y,t),.105,h)
        else:
            pad=.05 if name=='P' and case!='R' else 0
            y=gap(pulse(gap(pulse(gap(w,pad),.21,h),.25),.21,h),pad)
        out.append([s,n,case,q,k,a,name,(abs(y)**2)@C,abs(np.vdot(y,y).real-1)])
    print(s,n,case,q,flush=True)
    return out
if __name__=='__main__':
    for t in ['PLAN','engine','input','Mcoef','Mref']:verify(t)
    jobs=[(v.s,v.n,c,q,3,1) for v in read('graphs').query("f==1 and rep==0").itertuples() for c in (['R','L','S','LJ','SJ','LP','LD','LA'] if v.n==10 else ['LJ','SJ']) for q in (0,1)]
    with Pool(3) as pool:
        out=pool.map(test,jobs,chunksize=1)
    o=pd.DataFrame(sum(out,[]),columns='s n case q k a endpoint lab norm'.split())
    keys=['s','n','case','q','k','a']
    y=read('Mref').merge(read('Mcoef')[keys+['c0']],on=keys,validate='one_to_one').rename(columns={'c0':'mid'}).melt(id_vars=keys,value_vars=['Z','F','T','P','mid'],var_name='endpoint',value_name='calc')
    o=o.merge(y,on=keys+['endpoint'],validate='one_to_one')
    o['error']=abs(o.lab-o.calc)
    print(len(o),o.error.max(),o.norm.max())
    assert len(o)==100 and o.error.max()<1e-10
    o.to_csv(D/'ode.csv',index=False)
