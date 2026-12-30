"""Additional full propagation at both sides of each post-hoc crossing bracket."""
from predict import *
from pathlib import Path
out=Path('summary')
def work(arg):
    rows,(_,s,n,f,J,W)=arg
    lib=ct.CDLL('./respond.so')
    lib.create.argtypes=[ct.c_int,ptr,ptr];lib.create.restype=ptr
    lib.batch.argtypes=[ptr,ct.c_int,ct.c_int,ptr,ptr];lib.batch.restype=None
    lib.drop.argtypes=[ptr];lib.drop.restype=None
    H=lib.create(n,J.ctypes.data,W.ctypes.data)
    results=[]
    for z in rows.itertuples():
        for u,expected in [(z.start,z.left),(z.end,z.right)]:
            p=np.array([[5,q*np.pi,k*.25,.25+z.a*(2-k*.25),u/12,.25-u/6,u/12,.15]+[.105]*4 for q in [0,1] for k in range(1,9)],float)
            y=np.zeros((16,3))
            lib.batch(H,16,0,p.ctypes.data,y.ctypes.data)
            scores=y[:,0].reshape(2,8)
            G=scores[:,:4].max(1)-scores[:,4:].max(1)
            assert int(np.prod(np.where(G>=0,1,-1)))==expected
            results.append([s,z.a,u,expected,*G,*scores.ravel()])
    lib.drop(H)
    return results
if __name__=='__main__':
    roots=pd.read_csv(out/'roots.csv')
    inp=[(roots[roots.s==i[1]],i) for i in panels() if i[1] in roots.s.values]
    with Pool(5) as pool:
        a=pool.map(work,inp,chunksize=1)
    y=pd.DataFrame(sum(a,[]),columns='s a u expected Gplus Gminus'.split()+['Q%d%d'%(q,k) for q in (0,1) for k in range(1,9)])
    assert len(y)==len(roots)*2
    print('full scans, pulse scores, min abs gap',len(y),len(y)*16,y[['Gplus','Gminus']].abs().min().min())
    y.to_csv(out/'boundary_checks.csv',index=False)
    print(y[y.s==131250008].iloc[:,:6].to_string(index=False))

