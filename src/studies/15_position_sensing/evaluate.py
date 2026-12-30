from policies import *
def process(s,plan):
    y=np.load(D/('truth_%d.npz'%s))['truth']
    v=np.load(D/('pred_%d.npz'%s))
    q,g=nominal(s);n=g.shape[2];nrep=len(y)
    z=y.argmax(-1)
    nominal_winner=q.argmax(-1)
    active_real=v['active_real']>=0
    full_linear=v['linear'].argmax(-1)<4
    active_top=(q[:,:4].argmax(1),4+q[:,4:].argmax(1))
    winners=(y[:,:,:4].argmax(2),4+y[:,:,4:].argmax(2))
    changes=(winners[0]!=active_top[0])|(winners[1]!=active_top[1])
    obs_err=active_real!=(z<4)
    detail=[s,n,np.mean(z<4),switch(z<4).mean(),np.mean(changes),np.mean(obs_err),np.mean(full_linear!=(z<4)),np.mean((z<4)!=(nominal_winner<4)),np.mean(abs(y-v['linear'])),np.mean(abs(y-q)),np.sum(changes&obs_err),obs_err.sum()]
    rows=[]
    for l,tau in enumerate(noise):
        p=plan[plan.tau==tau]
        best=v['best%d'%l]
        act=np.unpackbits(v['active%d'%l],axis=2,bitorder='little').astype(bool)
        sector=best<4
        err=sector!=(z<4)
        switchbad=switch(sector)!=switch(z<4)
        chosen=y[np.arange(nrep)[None,:,None],np.arange(8)[None,None,:],best]
        loss=y.max(-1)-chosen
        sd=np.array([err.mean((1,2)),switchbad.mean((1,2)),(best!=z).mean((1,2)),loss.mean((1,2)),
            (act!=active_real).mean((1,2)),(act!=(z<4)).mean((1,2)),err.any(2).mean(1),
            ((z<4)&err).mean((1,2)),((z>=4)&err).mean((1,2)),
            ((switch(z<4))&switchbad).mean((1,2)),((~switch(z<4))&switchbad).mean((1,2))]).T
        sizes=subsets(n).sum(1)
        for t in p.itertuples():
            u=sd[t.mask] if t.mask!=-1 else sd[sizes==t.k].mean(0)
            rows.append([s,n,tau,t.k,t.method,t.mask,t.model,t.lower,*u])
    return rows,detail
def worker(s):
    return process(s,plans[plans.s==s])
def drawset(z):
    z=z.sort_values('s').reset_index(drop=True)
    rng=np.random.default_rng(150301)
    return z.s.values,np.hstack([rng.choice(a.index,(20000,len(a))) for _,a in z.groupby('f')])
def estimate():
    for k in ['PLAN','engine','input','nominal','policy','selection','predictions','truth']:verify(k)
    global plans
    plans=read('designs')
    with Pool(4) as pool:
        v=pool.map(worker,graphs(),chunksize=1)
    m=pd.DataFrame(sum([x[0] for x in v],[]),columns='s n tau k method mask model lower error sw_err peak_err loss simulated_active active_err any_err shortmiss longmiss switchfn switchfp'.split())
    h=pd.DataFrame([x[1] for x in v],columns='s n short switch changed active_miss linear_miss prior_miss linear_mae prior_mae swapped_wrong wrong'.split())
    g=read('graphs')
    m=m.merge(g[['s','f']],on='s',validate='many_to_one')
    write(h,'distortion');print(h.groupby('n').mean().T.round(6))
    write(m,'bygraph')
    def avg(a,idx):
        return a.groupby(idx)[list(m.columns[6:-1])].mean().reset_index()
    allv=avg(m,['n','tau','method','k']);write(allv,'curve')
    write(avg(m.query('tau==.02'),['n','f','method','k']),'strata')
    tests=[];bands=[];summ=[]
    for n in [10,12]:
        labels,ix=drawset(g[g.n==n])
        d=m[(m.n==n)&(m.tau==.02)]
        half=d[d.k==n//2].pivot(index='s',columns='method',values='error').loc[labels]
        for question,a in [('P1',half.Random-half.Risk),('P2',half.Strength-half.Risk),('P3',half.Risk),
                            ('Force',half.Force-half.Risk),('Gap',half.Gap-half.Risk),('Score',half.Score-half.Risk)]:
            v=a.values;primary=n==10 and question.startswith('P')
            prob=.05/6 if primary else .025
            l,r=np.quantile(v[ix].mean(1),[prob,1-prob])
            tests.append([n,question,primary,v.mean(),l,r,np.sum(v>0),np.sum(v<0),(l>0 if question!='P3' else r<.05) if primary else None])
        risk=d.query("method=='Risk'").pivot(index='s',columns='k',values='error').loc[labels].values
        mu=risk.mean(0)
        sim=risk[ix].mean(1);mx=np.quantile(abs(sim-mu).max(1),.95)
        for k,r in enumerate(mu):bands.append([n,k,r,max(0.,r-mx),min(1.,r+mx),mx])
        print(n,'primary half budget')
        print(allv.query("n==@n and tau==.02 and k==@n/2")[['method','model','simulated_active','active_err','error','sw_err','peak_err','loss','any_err']].to_string(index=False))
    for (n,tau,method),z in allv.groupby(['n','tau','method']):
        def first(col):
            hits=z[z[col]<=.05]
            return hits.k.min() if len(hits) else -1
        summ.append([n,tau,method,first('model'),first('error'),first('sw_err')])
    for y,k in [(pd.DataFrame(tests,columns='n test primary estimate lo hi positive negative passed'.split()),'tests'),(pd.DataFrame(bands,columns='n k mean lo hi radius'.split()),'bands'),(pd.DataFrame(summ,columns='n tau method model error sw_err'.split()),'thresholds')]:
        write(y,k);print(y.query("tau==.02").to_string(index=False) if k=='thresholds' else y.to_string(index=False))
if __name__=='__main__':estimate()
