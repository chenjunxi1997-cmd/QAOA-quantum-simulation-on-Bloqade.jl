from engine import *
def timed(job):
    s,orders=job
    L=ct.CDLL('./single.so')
    L.precompute.argtypes=[ptr];L.precompute.restype=ptr
    L.dropbench.argtypes=[ptr];L.dropbench.restype=None
    L.trial.argtypes=[ptr,I,ptr];L.trial.restype=None
    rows=[];times=[];mem={}
    for rep,order in enumerate(orders):
        loadstart=time.process_time()
        sim=Sim(s,'LJ');b=L.precompute(sim.obj)
        prefix=time.process_time()-loadstart
        for seq,mode in enumerate(order):
            name=['adaptive','M8','C4','C7','direct','C5','C6'][mode]
            v=np.full((2,2,17,19),np.nan)
            clock=time.perf_counter();cpu=time.process_time()
            L.trial(b,int(mode),v.ctypes.data)
            elapsed=time.process_time()-cpu;wall=time.perf_counter()-clock
            assert np.isfinite(v).all()
            times.append([s,rep,seq,name,prefix,elapsed,wall,v[:,:,0,1].sum()])
            if rep==0:
                mem[name]=v
                for a,q,t in np.ndindex(2,2,17):rows.append([s,a,q,t/16,name,*v[a,q,t]])
            else:assert np.all(v==mem[name])
        L.dropbench(b)
        print(s,rep,round(sum(row[5] for row in times[-7:]),3),flush=True)
    return rows,times
if __name__=='__main__':
    for f in ['PLAN','engine','input','bench','Mcoef']:verify(f)
    seed=np.random.default_rng(140303)
    jobs=[(g.s,[seed.permutation(7) for j in range(3)]) for g in read('graphs').query("n==10 and rep<2").itertuples()]
    with Pool(int(sys.argv[1])) as pool:
        out=pool.map(timed,jobs,chunksize=1)
    scores=pd.DataFrame(sum([x[0] for x in out],[]),columns='s a q u method m calls unresolved'.split()+['y%d'%k for k in range(1,9)]+['e%d'%k for k in range(1,9)])
    times=pd.DataFrame(sum([x[1] for x in out],[]),columns='s rep seq method prefix cpu wall calls'.split())
    assert len(scores)==4760 and len(times)==210
    scores.to_csv(D/'scan2.csv',index=False)
    times.to_csv(D/'times2.csv',index=False)
    lock('timing2',[D/'scan2.csv',D/'times2.csv'])
