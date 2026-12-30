from stress import *
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
def direct(s,d,k,alpha,q,use_offset):
    J,W,z=setup(s,d);n=len(J);N=1<<n
    t=np.arange(N);b=((t[:,None]>>np.arange(n))&1).astype(float)
    diagonal=2*((b@J)*b).sum(1)-2*b@J.sum(1)-use_offset*(b@z)
    c=((b@W)*(1-b)).sum(1)
    eye=sp.diags(diagonal,format='csr',dtype=complex)
    plus=sp.csr_matrix((N,N),dtype=complex)
    for j in range(n):
        low=t[(t&(1<<j))==0]
        plus+=sp.csr_matrix((np.ones(len(low)),(low+(1<<j),low)),shape=(N,N))
    def pulse(y,time,field):
        H=eye+field*plus+np.conj(field)*plus.T
        return expm_multiply(-1j*time*H,y)
    y=np.zeros(N,complex);y[0]=1.
    y=pulse(y,.1,2.5j*np.pi)
    a,bs=schedule(s,5,k/4,alpha)
    for l in range(5):
        y=pulse(y*np.exp(-1j*diagonal*a[l]),bs[l],7.85*np.exp(1j*q*np.pi/4) if l else 7.85)
    return abs(y)**2,c
def check():
    errs=[];diff=[];coinc=[]
    for f in [1,2]:
        for n in [10,12]:
            s=next(int(r['s']) for r in rows('graphs') if int(r['f'])==f and int(r['n'])==n)
            for d,k,a,q,j in [(0,2,1,3,0),(2,6,.5,2,0),(4,1,0,4,1)]:
                J,W,z=setup(s,d)
                h=params(s,5,k/4,a,q);m=Sim(J,W,z*j)
                p,c=direct(s,d,k,a,q,j)
                y=m.prob(h)
                errs.append([abs(p@c-y@m.C),abs(p-y).max(),abs(c-m.C).max()])
                if j==0:
                    coinc.append(abs(Bank(J,W).score([h],0)[0,0]-Bank(J,W,n).score([h],0)[0,0]))
                if j and n==10:
                    from numpy.polynomial.hermite import hermgauss
                    t,w=hermgauss(36)
                    e=integrate(m,s,k,n)
                    for i,q in enumerate(qs):
                        avg=np.zeros(1<<n)
                        for x,r in zip(t,w):
                            h[1]=q*np.pi/4+np.sqrt(.1)*x
                            avg+=m.prob(h)*r/np.sqrt(np.pi)
                        diff.append(abs(e[i]-avg).max())
    print('lab frame vs SIMD, 12 trials, max |Q|, |p|, |C| errors',np.max(errs,axis=0))
    print('Fourier vs 36 point Gaussian quadrature max probability error',max(diff))
    print('untruncated vs full max error',max(coinc))
    assert max(np.max(errs),max(diff),max(coinc))<1e-10
if __name__=='__main__':check()
