from design import *
import ctypes as ct,pandas as pd,sys,time
from multiprocessing import Pool
from functools import lru_cache
def read(n):return pd.read_csv(D/(n+'.csv'),float_precision='round_trip')
@lru_cache(None)
def tables():return read('sites'),read('edges'),read('graphs')
def params(s,case):
    st,ed,g=tables()
    a=st[st.s==s].sort_values('i')
    b=ed[ed.s==s]
    n=len(a)
    x=a[['x','y','z']].to_numpy()
    j0=coupling(x);j=j0.copy()
    pert=case[-1]
    if pert in 'PJ':j=coupling(x+a[['dx','dy','dz']].to_numpy())
    target=2*j0.sum(axis=1)
    if pert in 'DJ':target+=a.det.to_numpy()
    gain=1+(float(g[g.s==s].amp.iloc[0]) if pert in 'AJ' else 0)
    W=np.zeros((n,n));W[b.i,b.j]=b.w;W=(W+W.T)/W.sum()
    return n,np.ascontiguousarray(j),W,np.ascontiguousarray(target-2*j.sum(axis=1)), 'RLS'.index(case[0]),gain
ptr=ct.c_void_p
I=ct.c_int
lib=ct.CDLL('./wave.so')
lib.loadwave.argtypes=[I,ptr,ptr,ptr,I,ct.c_double];lib.loadwave.restype=ptr
for name,t in [('closewave',[ptr]),('predict',[ptr,I,I,I,ptr]),('reference',[ptr,I,I,I,I,ptr])]:
    fn=getattr(lib,name);fn.argtypes=t;fn.restype=None
class Sim:
    def __init__(self,s,case):
        n,j,w,off,m,gain=params(s,case)
        self.obj=lib.loadwave(n,j.ctypes.data,w.ctypes.data,off.ctypes.data,m,gain)
    def __del__(self):
        if getattr(self,'obj',None):lib.closewave(self.obj)
def run(t):
    s,n,f,case,kind=t
    start=time.monotonic();cpu=time.process_time()
    sim=Sim(s,case)
    out=[];large=int(n>=16)
    for k,a,q in ([(3,1,0)] if large else [(k,a,q) for a,q,j in np.ndindex(2,2,8) for k in [j+1]]):
        if kind=='coef':
            z=np.full(20,np.nan);lib.predict(sim.obj,k,a,q,z.ctypes.data)
        else:
            z=np.full(3 if large else 5,np.nan);lib.reference(sim.obj,k,a,q,large,z.ctypes.data)
        assert np.isfinite(z).all()
        out.append([s,n,f,case,a,q,k,*z])
    print(kind,s,n,case,round(time.monotonic()-start,3),round(time.process_time()-cpu,3),flush=True)
    return out
keys=['s','n','f','case','a','q','k']
def tasks(panel,kind):
    for g in read('graphs').query('panel==@panel').sort_values(['n','s'],ascending=[False,True]).itertuples():
        for case in (['LJ'] if panel=='L' else ['R','L','S','LJ','SJ']+(['LP','LA','LD'] if g.n==10 else [])):
            yield g.s,g.n,g.f,case,kind
def execute(panel,kind,workers):
    for f in ['PLAN','input','engine']+([panel+'coef'] if kind=='ref' else []):verify(f)
    with Pool(workers) as pool:
        out=sum(pool.map(run,list(tasks(panel,kind)),chunksize=1),[])
    col=['c%d'%k for k in range(9)]+['theta','diam','norm']+['h%d'%k for k in range(9,17)] if kind=='coef' else (['Z','F','norm'] if panel=='L' else ['Z','F','T','P','norm'])
    y=pd.DataFrame(out,columns=keys+col)
    assert len(y)==(3 if panel=='L' else 6240) and not y.duplicated(keys).any()
    y.to_csv(D/(panel+kind+'.csv'),index=False)
    lock(panel+kind,[D/(panel+kind+'.csv')])
    print(panel+kind,'locked',flush=True)
if __name__=='__main__':
    execute(sys.argv[1],sys.argv[2],int(sys.argv[3]))
