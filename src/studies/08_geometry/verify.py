from run import *
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
def direct(s,p,x,alpha,q,sig):
    J,W,_=setup(s,sig);n=len(J);N=1<<n
    # Bit occupations and physical detuning in the lab basis (global energy offset harmless).
    k=np.arange(N);b=((k[:,None]>>np.arange(n))&1).astype(float)
    d=2*((b@J)*b).sum(1)-2*b@J.sum(1)
    c=((b@W)*(1-b)).sum(1)
    eye=sp.diags(d,format='csr',dtype=complex)
    plus=sp.csr_matrix((N,N),dtype=complex)
    for j in range(n):
        low=k[(k&(1<<j))==0]
        plus+=sp.csr_matrix((np.ones(len(low)),(low+(1<<j),low)),shape=(N,N))
    def pulse(y,t,z):
        H=eye+z*plus+np.conj(z)*plus.T
        return expm_multiply(-1j*t*H,y)
    y=np.zeros(N,complex);y[0]=1.
    y=pulse(y,.1,2.5j*np.pi)
    a,bs=schedule(s,p,x,alpha)
    for l in range(p):
        y=pulse(y*np.exp(-1j*d*a[l]),bs[l],7.85*np.exp(1j*q*np.pi/4) if l else 7.85)
        if l==0:
            w=abs(y)**2
            def std(v):return np.sqrt(w@((v-w@v)**2))
            stdD,stdN=std(d),std(b.sum(1))
    return np.array([abs(y)**2@c,stdD,stdN])
if __name__=='__main__':
    errs=[]
    for s in [8110100,8110200,8112100,8112200]:
        for p,k,alpha,q,sig in [(3,6,0,4,0),(5,2,.5,1,.08),(5,7,1,3,0)]:
            j,w,_=setup(s,sig);h=np.array([params(s,p,k/4,alpha,q)])
            model=Bank(j,w)
            a=model.score(h,0)[0];b=direct(s,p,k/4,alpha,q,sig)
            errs.append(abs(a-b))
            assert np.allclose(model.score(h,2),Bank(j,w,len(j)).score(h,2),atol=1e-12,rtol=0.)
    print('Independent pulses',len(errs),'max errors Q stdD stdN',np.array(errs).max(0))
    assert np.max(errs)<1e-9
