"""Simulate measurement means for locked stress test. Does not expose probabilities to selection rules."""
from run import *
lib.noisy.argtypes=[ct.c_int,ptr,ptr,ptr];lib.noisy.restype=ptr
lib.law.argtypes=[ptr,ptr,ptr,ptr,ptr];lib.law.restype=None
class Sim:
    def __init__(self,J,W,z):
        self.obj=lib.noisy(len(J),J.ctypes.data,W.ctypes.data,z.ctypes.data)
        self.C=np.empty(1<<len(J))
    def __del__(self):lib.drop(self.obj)
    def prob(self,h):
        p=np.empty_like(self.C);v=np.empty(3)
        lib.law(self.obj,h.ctypes.data,v.ctypes.data,p.ctypes.data,self.C.ctypes.data)
        assert abs(v[0]-p@self.C)<2e-11
        return p
qs=[0,3,4];budgets=[256,4096];reps=24
def integrate(m,s,k,n,r=.1,L=None):
    # Cost and detuning diagonal, all subsequent mixers at same phase.
    L=L or 2*n+1
    h=params(s,5,k/4,0.,0)
    vs=[]
    for j in range(L):
        h[1]=j*2*np.pi/L;vs.append(m.prob(h))
    f=np.fft.fft(vs,axis=0)/L
    nu=np.rint(np.fft.fftfreq(L)*L)
    y=(np.exp(1j*np.outer(np.array(qs)*np.pi/4,nu)-r*h[3]*nu**2)@f)
    assert abs(y.imag).max()<2e-11 and y.real.min()>-2e-11 and abs(y.real.sum(1)-1).max()<2e-10
    return np.maximum(y.real,0)
def samples(cost,p,rng):
    # Four paired blocks with total m/2, m and 2m. Fixed candidate order.
    y=np.empty((2,reps,3))
    for j,m in enumerate(budgets):
        b=rng.multinomial(m//2,p/p.sum(),size=(reps,4))
        h=b@cost/(m//2)
        y[j]=np.stack([h[:,0],h[:,:2].mean(1),h.mean(1)],1)
    return y
def stress():
    for key in ['INPUT','PLAN','proxy','anchor','shift']:verify(key)
    records=[];sr=[];t0=time.time()
    for g in rows('graphs'):
        s,n,f=map(int,g.values())
        if n!=10:continue
        for d in range(5):
            J,W,z=setup(s,d)
            m0=Sim(J,W,z*0);m1=Sim(J,W,z)
            for k in range(1,9):
                clean=np.array([m0.prob(params(s,5,k/4,0,q)) for q in qs])
                static=np.array([m1.prob(params(s,5,k/4,0,q)) for q in qs])
                noisy=integrate(m1,s,k,n)
                for i,q in enumerate(qs):
                    cost=m0.C
                    records.append(dict(s=s,n=n,f=f,d=d,a=0.,q=q,k=k,ideal=clean[i]@cost,detuned=static[i]@cost,noisy=noisy[i]@cost,sd=np.sqrt(noisy[i]@cost**2-(noisy[i]@cost)**2)))
                    sr.append(np.stack([samples(cost,law[i],np.random.default_rng([s+4000000,d,k,q,j])) for j,law in enumerate((clean,noisy))]))
        print('stress',s,len(records),round(time.time()-t0,1),flush=True)
    save('stress',records)
    np.save(D/'samples.npy',np.stack(sr),allow_pickle=False)
    lock('stress',[D/'stress.csv',D/'samples.npy'])
if __name__=='__main__':stress()
