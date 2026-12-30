"""Independent explicit-occupation dynamics and directional jets, evaluated without C++."""
from common import *
from scipy.sparse import csr_matrix
from scipy.integrate import solve_ivp
def one(task):
    s,mode,q=task
    x,j,w=layout(s);n=len(j);i,k=np.triu_indices(n,1)
    d=.08*rng(s,3,0).normal(size=(n,3))
    if mode!='gold':
        policy='Risk' if n<=12 else 'Strength'
        mask=int(np.load(D/f'design_{s}.npz')[policy][n//2])
        d=(16/17)*(d+.02*rng(s,4,0).normal(size=x.shape))*((mask>>np.arange(n))%2)[:,None]
    count=3 if mode=='jet' else 1
    m=3;alpha=1;L0=1<<n
    b=np.arange(L0);oc=((b[:,None]>>np.arange(n))&1).astype(float)
    rr=x[i]-x[k];r2=(rr**2).sum(1);J0=2*np.pi*862690/r2**3
    det=(np.bincount(i,J0,minlength=n)+np.bincount(k,J0,minlength=n))/2
    delta=d[i]-d[k];a=(delta*rr).sum(1)/r2
    J1=-6*a*J0;J2=(24*a**2-3*(delta**2).sum(1)/r2)*J0
    J=J0 if count==3 else 2*np.pi*862690/np.linalg.norm(rr+delta,axis=1)**6
    C=np.zeros(L0);D0=-oc@det;D1=np.zeros(L0);D2=np.zeros(L0)
    for t,(u,v) in enumerate(zip(i,k)):
        C+=w[u,v]*abs(oc[:,u]-oc[:,v]);o=oc[:,u]*oc[:,v]
        D0+=J[t]*o;D1+=J1[t]*o;D2+=J2[t]*o
    A=csr_matrix((L0,L0),dtype=float)
    for u in range(n):
        v=b[oc[:,u]==0];A+=csr_matrix((np.ones(len(v)),(v+(1<<u),v)),shape=A.shape)
    Y=1j*(A-A.T);X=(A+A.T).astype(complex)
    def block(state,T,ampl,op,up=0):
        def rhs(t,y):
            g=ampl*(1. if not up else (t/T if up>0 else 1-t/T))
            z=y.reshape((count,L0));k=D0*z+g*(op@z.T).T
            if count==3:
                k[1]+=D1*z[0];k[2]+=D1*z[1]+D2*z[0]
            return -1j*k.ravel()
        sol=solve_ivp(rhs,[0,T],state.ravel(),method='DOP853',rtol=4e-12,atol=2e-15,t_eval=[T])
        assert sol.success
        return sol.y[:,-1].reshape((count,L0))
    def pulse(y,time,h,op=X):
        for dur,tag in [(.05,1),(time-.05,0),(.05,-1)]:
            if mode!='split':y=block(y,dur,h,op,tag)
            else:
                for t in range(2):
                    dt=dur/2;z=[.25,.75][t]
                    g=h*(1. if not tag else (z if tag==1 else 1-z))
                    y=wait(y,dt/2)
                    # Direct tensor rows implement all identical single-site rotations.
                    c=np.cos(dt*g);a=np.sin(dt*g)
                    for bit in range(n):
                        p=y.reshape(-1,2,1<<bit)
                        zero=p[:,0].copy();one=p[:,1].copy()
                        p[:,0]=c*zero+(-a if op is Y else -1j*a)*one
                        p[:,1]=c*one+(a if op is Y else -1j*a)*zero
                    y=wait(y,dt/2)
        return y
    def wait(y,t):
        out=y.copy()
        if count==3:
            out[2]+=-1j*t*D1*y[1]+(-1j*t*D2-.5*(t*D1)**2)*y[0]
            out[1]+=-1j*t*D1*y[0]
        return out*np.exp(-1j*t*D0)
    y=np.zeros((count,L0),complex);y[0,0]=1.
    y=pulse(y,.10,2.5*np.pi,Y)
    y=wait(pulse(wait(y,m*.25),.15,7.85),.25+alpha*(2-m*.25))
    out=[]
    for u in range(2):
        h=7.85*(1-2*q);z=pulse(y,.105,h)
        for t in (u/12,.25-u/6,u/12):z=pulse(wait(z,t),.105,h)
        a=(abs(z[0])**2)@C
        if count==3:
            b1=2*np.vdot(z[0],C*z[1]).real
            b2=2*np.vdot(z[0],C*z[2]).real+np.vdot(z[1],C*z[1]).real
        else:b1=b2=np.nan
        out.append([s,n,mode,4*u+2*alpha+q,m-1,a,b1,b2,abs(np.vdot(z[0],z[0])-1)])
    print(s,mode,q,flush=True)
    return out
if __name__=='__main__':
    for t in ['PLAN','input','prep','masksLS','masksM','ode']:verify(t)
    z=read('graphs').query("rep==0")
    jobs=[(v.s,m,q) for v in z.itertuples() if v.panel=='M' for m,q in [('gold',0),('gold',1),('jet',0),('split',0)]]
    jobs+=[(v.s,m,0) for v in z.itertuples() if v.panel=='L' and v.f==1 for m in ['gold','split']]
    jobs=jobs[::-1]
    with Pool(int(sys.argv[1])) as pool:
        a=pool.map(one,jobs,chunksize=1)
    df=pd.DataFrame(sum(a,[]),columns='s n mode h k Q d1 d2 norm'.split())
    write(df,'independent',D);lock('odeout',[D/'independent.csv'])

