from predict import *
from numpy.polynomial.chebyshev import chebval,chebfit
def worker_grid(args):
    tag,s,n,f,J,W=args
    sim=ct.CDLL('./reference.so').grid
    sim.argtypes=[ct.c_int,ptr,ptr,ct.c_int,ptr,ptr]
    sim.restype=None
    test=np.arange(9)/8
    nodes=lambda m: (1+np.cos(np.pi*(np.arange(m)+.5)/m))/2
    roots=[nodes(4),nodes(7)]
    u=np.r_[test,*roots]
    a=np.full((8,2,2,29),np.nan)
    start=time.monotonic()
    sim(n,J.ctypes.data,W.ctypes.data,len(u),u.ctypes.data,a.ctypes.data)
    assert np.isfinite(a).all()
    rows=[];extra=[]
    for k,i,q in np.ndindex(8,2,2):
        v=a[k,i,q]
        inter=[]
        for x,y in zip(roots,[v[9:13],v[13:20]]):
            cf=chebfit(2*x-1,y,len(x)-1)
            assert abs(chebval(2*x-1,cf)-y).max()<2e-13
            inter.append(chebval(2*test-1,cf))
        prefix=[tag,s,n,f,i,q,k+1]
        for j,t in enumerate(test):rows.append([*prefix,t,v[j],v[j+20],inter[0][j],inter[1][j]])
        for j in range(9,20):extra.append([*prefix,4 if j<13 else 7,u[j],v[j]])
    print('held-out scores',s,n,round(time.monotonic()-start,2),flush=True)
    return rows,extra
if __name__=='__main__':
    for t in ['PLAN','input','theory','prediction','refcode']:verify(t)
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 6) as pool:
        out=pool.map(worker_grid,list(panels()),chunksize=1)
    ref=pd.DataFrame(sum([x[0] for x in out],[]),columns=keys+['u','truth','kick','cheb4','cheb7'])
    ext=pd.DataFrame(sum([x[1] for x in out],[]),columns=keys+['m','u','truth'])
    assert len(ref)==120*32*9 and len(ext)==120*32*11
    ref.to_csv(D/'ref.csv',index=False)
    ext.to_csv(D/'nodes.csv',index=False)
    lock('reference',[D/t for t in ['ref.csv','nodes.csv']])
