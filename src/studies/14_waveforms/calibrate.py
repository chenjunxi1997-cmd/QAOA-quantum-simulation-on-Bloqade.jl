from engine import *
def one(t):
    s,rep=t
    n,j,w,off,m,gain=params(s,'L')
    st,_,_=tables()
    v=st[st.s==s].sort_values('i')
    dx=.08*rng(s,rep).normal(size=(n,3))
    d=coupling(v[['x','y','z']].to_numpy()+dx)
    o=np.ascontiguousarray(2*(j.sum(1)-d.sum(1)))
    rows=[]
    for label,A,b in [('frozen',d,o),('retuned',d,off),('field',j,o)]:
        obj=lib.loadwave(n,A.ctypes.data,w.ctypes.data,b.ctypes.data,m,gain)
        for a,q,k in np.ndindex(2,2,8):
            z=np.full(3,np.nan)
            lib.reference(obj,k+1,a,q,1,z.ctypes.data)
            rows.append([s,rep,label,a,q,k+1,*z])
        lib.closewave(obj)
    print(s,rep,flush=True)
    return rows
if __name__=='__main__':
    for t in ['PLAN','engine','input','Mref','calibration']:verify(t)
    jobs=[(v.s,r) for v in read('graphs').query("n==10").itertuples() for r in (31,32)]
    with Pool(2) as pool:
        out=pool.map(one,jobs,chunksize=1)
    w=pd.DataFrame(sum(out,[]),columns='s rep kind a q k Z F norm'.split())
    assert len(w)==2880 and not w.isna().any().any()
    w.to_csv(D/'calibration.csv',index=False)
    lock('calout',[D/'calibration.csv'])
