from design import D,verify,lock
import ctypes as ct,numpy as np,pandas as pd,sys,time
from multiprocessing import Pool
def read(n):return pd.read_csv(D/(n+'.csv'),float_precision='round_trip')
def panels():
    e=read('edges')
    for v in read('graphs').itertuples():
        a=e[e.s==v.s];n=v.n
        assert len(a)==n*(n-1)//2
        J=np.zeros((n,n));W=J.copy()
        J[a.i,a.j]=a.J;W[a.i,a.j]=a.w
        yield v.panel,v.s,n,v.f,J+J.T,(W+W.T)/W.sum()
ptr=ct.c_void_p
def worker(args):
    tag,s,n,f,J,W=args
    sim=ct.CDLL('./respond.so').responses
    sim.argtypes=[ct.c_int,ptr,ptr,ptr]
    sim.restype=None
    a=np.full((8,2,2,2,47),np.nan)
    start=time.monotonic()
    sim(n,J.ctypes.data,W.ctypes.data,a.ctypes.data)
    assert np.isfinite(a).all()
    rows=[]
    for k,i,q,c in np.ndindex(8,2,2,2):
        v=a[k,i,q,c]
        rows.append([tag,s,n,f,i,q,k+1,c/2,*v[:11],*v[11:22],*v[29:44]])
    print('coefficients',s,n,round(time.monotonic()-start,2),flush=True)
    return rows
keys='panel s n f a q k'.split()
if __name__=='__main__':
    for t in ['PLAN','input','theory']:verify(t)
    names=keys+['center']+['c'+str(i) for i in range(9)]+['width','norm_err']
    for p in (4,8):
        names+=['p%d_'%p+t for t in ['d1','d2','d3','state','norm','mu','sigma']+['h'+str(i) for i in range(p+1,2*p+1)]]
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 6) as pool:
        out=pd.DataFrame(sum(pool.map(worker,list(panels()),chunksize=1),[]),columns=names)
    assert len(out)==120*64 and not out.duplicated(keys+['center']).any()
    out.to_csv(D/'response.csv',index=False)
    lock('prediction',[D/'response.csv'])
    print('Prediction archive locked')
