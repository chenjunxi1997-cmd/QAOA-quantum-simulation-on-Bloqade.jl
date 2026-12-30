from common import *
import ctypes as ct
lib=ct.CDLL('./sim.so')
args=[ct.c_int]+4*[ct.c_void_p]
lib.gold.argtypes=args;lib.gold.restype=ct.c_double
lib.sensitivity.argtypes=args;lib.sensitivity.restype=None
def call(fn,J,W,off,b):
    assert all(v.dtype==np.float64 and v.flags.c_contiguous for v in (J,W,off,b))
    return fn(len(J),J.ctypes.data,W.ctypes.data,off.ctypes.data,b.ctypes.data)
def ref(x,j,w):
    actual=coupling(x);off=2*(j-actual).sum(1)
    y=np.full((8,8),np.nan)
    drift=call(lib.gold,actual,w,off,y)
    assert drift<1e-10 and np.isfinite(y).all()
    return y,drift
def gradients(s):
    start=time.process_time()
    x,j,w=layout(s);n=len(x)
    a,b=np.triu_indices(n,1)
    y=np.full((8,8,len(a)+2),np.nan)
    call(lib.sensitivity,j,w,np.zeros(n),y)
    assert np.isfinite(y).all()
    f=-6*(j[a,b]/np.sum((x[a]-x[b])**2,axis=1))[:,None]*(x[a]-x[b])
    G=np.zeros((8,8,n,3))
    for k,(i,l) in enumerate(zip(a,b)):
        term=y[:,:,k+2,None]*f[k]
        G[:,:,i]+=term;G[:,:,l]-=term
    cpu=time.process_time()-start
    base,dr=ref(x,j,w)
    err=abs(base-y[:,:,0]).max()
    trans=abs(G.sum(2)).max()
    torque=abs(np.cross(x,G).sum(2)).max()
    phase=abs(y[:,:,1]).max()
    assert max(err,trans,torque,phase)<1e-9,(s,err,trans,torque,phase)
    r=tables()[2].loc[s]
    fd=np.nan
    if r.rep==0:
        u=rng(s,7).normal(size=x.shape);u/=np.linalg.norm(u)
        h=2e-5
        diff=(ref(x+h*u,j,w)[0]-ref(x-h*u,j,w)[0])/(2*h)
        fd=abs(diff-np.sum(G*u,axis=(-1,-2))).max()
        assert fd<1e-7,(s,fd)
    np.savez(rootfile(s),Q=y[:,:,0],grad=G,pair=y[:,:,2:])
    print(s,n,round(cpu,3),err,fd,flush=True)
    return [s,n,cpu,err,dr,trans,torque,phase,fd]
def truth(s):
    t=time.process_time()
    x,j,w=layout(s);d,e=obs(s)
    Y=[];dr=0.
    for field in d:
        y,a=ref(x+field,j,w)
        dr=max(dr,a);Y.append(y)
    np.savez(D/('truth_%d.npz'%s),truth=np.array(Y))
    print(s,len(x),len(d),round(time.process_time()-t,3),flush=True)
    return [s,len(x),len(d),time.process_time()-t,dr]
if __name__=='__main__':
    phase=sys.argv[1]
    for f in ['PLAN','input','engine']+(['nominal','policy','selection','predictions'] if phase=='truth' else []):verify(f)
    f,cols=('nominal','s n cpu nominal_err norm_err trans torque phase fd') if phase=='grad' else ('truth','s n draws cpu norm_err')
    with Pool(int(sys.argv[2])) as pool:
        out=pool.map(gradients if phase=='grad' else truth,graphs(),chunksize=1)
    write(pd.DataFrame(out,columns=cols.split()),f,D)
    lock(f,[D/(f+'.csv')]+[D/(f+'_%d.npz'%s) for s in graphs()])
    print(f,'locked')
