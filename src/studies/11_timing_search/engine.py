from design import *
import ctypes as ct
from itertools import product
from functools import lru_cache
import pandas as pd
def read(k):return pd.read_csv(D/(k+'.csv'),float_precision='round_trip')
lib=ct.CDLL('./spin.so')
ptr=ct.c_void_p
lib.newcontrol.argtypes=[ct.c_int,ptr,ptr,ptr,ptr,ct.c_int];lib.newcontrol.restype=ptr
lib.releasec.argtypes=[ptr];lib.releasec.restype=None
lib.runseq.argtypes=[ptr,ct.c_int,ptr,ptr];lib.runseq.restype=None
@lru_cache(None)
def tables():return read('sites'),read('edges')
@lru_cache(None)
def instance(s,d):
    x,e=tables();e=e[e.s==s];x=x[(x.s==s)&(x.d==d)].sort_values('i')
    J=coupling(x[['x','y','z']].to_numpy());obs=coupling(x[['mx','my','mz']].to_numpy())
    W=np.zeros_like(J);W[e.i,e.j]=e.w;W+=W.T
    if d==0:assert abs(J[e.i,e.j]-e.J).max()<2.e-12
    return J,obs,W*(2/W.sum())
def parameter(s,d,model):
    j,m,w=instance(s,d)
    est=m if model in ['measured','mq'] else (instance(s,0)[0] if model in ('frozen','slots','area') else j)
    det=2*est.sum(axis=1)
    if model not in ('exact','measured'):det=np.rint(det*20)/20
    mode={'slots':1,'area':2}.get(model,0)
    return j,w,det,mode
class Simulator:
    def __init__(self,s,d,model):
        j,w,det,mode=parameter(s,d,model);offset=det-2*j.sum(axis=1)
        assert j.flags.c_contiguous and w.flags.c_contiguous and det.flags.c_contiguous
        self.v=lib.newcontrol(len(j),j.ctypes.data,w.ctypes.data,offset.ctypes.data,det.ctypes.data,mode)
    def __del__(self):
        if getattr(self,'v',0):lib.releasec(self.v)
    def eval(self,h):
        h=np.ascontiguousarray(h,dtype=float).reshape(-1,12)
        z=np.zeros((len(h),2))
        lib.runseq(self.v,len(h),h.ctypes.data,z.ctypes.data)
        assert np.all((z[:,0]>=0)&(z[:,0]<=1)) and abs(z[:,1]-1).max()<2e-10
        return z
def pack(a,b,phase):
    p=len(a);h=np.zeros(12)
    h[:2]=[p,1-2*phase];h[2:2+p]=a;h[7:7+p]=b
    return h
def point(s,tail,a,phase,k,rounded=False):
    x=k*.25
    if tail=='p3':b=[.21]*2;g=[.25]
    elif tail=='p4':b=[.14]*3;g=[.125]*2
    elif tail=='random':
        r=rng(s,3)
        def prop(k):
            v=r.uniform(.8,1.2,k);return v/v.sum()
        b=.42*prop(4);g=.25*prop(3)
    else:
        u=float(tail);b=[.105]*4;g=[u/12,.25-u/6,u/12]
        if rounded:
            assert u==1.
            g=[.083,.084,.083]
    h=pack([x,.25+a*(2-x),*g],[.15,*b],phase)
    assert np.isclose(h[2:].sum(),1.07+x+a*(2-x))
    return h
tags=list(product((0,1),(0,1),range(1,9)))
tails=['p3','0','0.25','0.5','0.75','1','p4','random']
models=['exact','quant','measured','mq','frozen','slots','area']
def run(job):
    s,d,model=job
    sim=Simulator(s,d,model)
    vs=tails if not d else ['p3','1']
    labels=[(t,a,q,k) for t in vs for a,q,k in tags]
    h=np.array([point(s,t,a,q,k,model in ('slots','area')) for t,a,q,k in labels])
    y=sim.eval(h)
    return [(s,d,model,*l,Q,norm) for l,(Q,norm) in zip(labels,y)]
if __name__=='__main__':
    from multiprocessing import Pool
    import sys,time
    verify('PLAN');verify('input');verify('engine')
    graphs=read('graphs').s.tolist();tables()
    frames=[]
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 6) as pool:
        for name,group in [('nominal',[(0,'exact')]),('device',list(product((1,2),models)))]:
            now=time.time();jobs=[(s,d,model) for d,model in group for s in graphs]
            rows=[]
            for j,t in enumerate(pool.imap(run,jobs)):
                rows.extend(t)
                if (j+1)%60==0:print(name,j+1,len(rows),round(time.time()-now,2),flush=True)
            out=pd.DataFrame(rows,columns='s d model tail a q k Q norm'.split())
            out.to_csv(D/(name+'.csv'),index=False)
            lock(name,[D/(name+'.csv')])
            print(name,'max norm error',abs(out.norm-1).max(),flush=True)

