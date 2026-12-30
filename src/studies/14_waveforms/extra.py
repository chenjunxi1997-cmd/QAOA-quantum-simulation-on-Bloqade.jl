from engine import *
def one(t):
    s,n,f,k,q,kind=t;start=time.monotonic()
    sim=Sim(s,'LJ')
    if kind=='coef':
        z=np.full(20,np.nan);lib.predict(sim.obj,k,1,q,z.ctypes.data)
    else:
        z=np.full(3,np.nan);lib.reference(sim.obj,k,1,q,1,z.ctypes.data)
    assert np.isfinite(z).all()
    print(kind,n,k,q,round(time.monotonic()-start,3),flush=True)
    return [s,n,f,'LJ',1,q,k,*z]
if __name__=='__main__':
    kind=sys.argv[1]
    for f in ['PLAN','input','engine','extra']+(['Ecoef'] if kind=='ref' else []):verify(f)
    jobs=[(g.s,g.n,g.f,k,q,kind) for g in read('graphs').query("panel=='L'").sort_values('n',ascending=False).itertuples() for k in range(1,9) for q in range(2) if (k,q)!=(3,0) and (g.n<20 or k==3)]
    with Pool(int(sys.argv[2])) as pool:
        out=pool.map(one,jobs,chunksize=1)
    col=['c%d'%k for k in range(9)]+['theta','diam','norm']+['h%d'%k for k in range(9,17)] if kind=='coef' else ['Z','F','norm']
    y=pd.DataFrame(out,columns=keys+col)
    assert len(y)==31 and not y.duplicated(keys).any()
    y.to_csv(D/('E'+kind+'.csv'),index=False)
    lock('E'+kind,[D/('E'+kind+'.csv')])
    print('E'+kind,'locked',flush=True)
