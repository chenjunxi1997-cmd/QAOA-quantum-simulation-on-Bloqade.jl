from analysis9 import *
def device():
    for k in ('PLAN','stress','shift','proxy','anchor'):verify(k)
    x=pd.read_csv(D/'stress.csv');u=np.load(D/'samples.npy',allow_pickle=False)
    assert u.shape==(1920,2,2,24,3)
    x['row']=np.arange(len(x))
    x=x.merge(pd.read_csv(D/'proxy.csv'),on=keys+['k'],validate='one_to_one')
    x=x.merge(pd.concat([pd.read_csv(D/(k+'.csv')) for k in ('anchor','shift')]),on=keys+['k'],validate='one_to_one')
    assert len(x)==1920 and abs(x.ideal-x.Q).max()<2e-11
    x=x.sort_values(['s','q','d','k'])
    u=u[x.row].reshape(16,3,5,8,2,2,24,3)
    assert (x.d.values.reshape(16,3,5,8)==np.arange(5)[None,None,:,None]).all()
    assert (x.k.values.reshape(-1,8)==np.arange(1,9)).all()
    def mat(v):return x[v].values.reshape(16,3,5,1,8)
    def split(v):return v[:,:,:1],v[:,:,1:]
    def expand(v):return np.broadcast_to(v,shape)
    def bcast(v):return np.broadcast_to(v,shape[:-1])
    lab=x[x.d>0].iloc[::8][keys].reset_index(drop=True)
    time=1.17+np.arange(1,9)/4
    local0,local=split(mat('local'));match0,match=split(mat('match'))
    perf=[];calls=[];allg=[];audit=[]
    for noise,name in enumerate(['ideal','noisy','detuned']):
        val0,val=split(mat(name))
        for mode,m in enumerate([256,4096,0]):
            if name=='detuned' and m:continue
            R=24 if m else 1
            shape=(16,3,4,R,8)
            if m:
                z=u[:,:,:,:,noise,mode,:,:].transpose(0,1,2,4,3,5)
                z0,z1=split(z)
                measured=z0[...,1];half=z1[...,0];std=z1[...,1];twice=z1[...,2]
                audit.append(dict(noise=name,m=m,max_mean_delta=np.max(abs(z[...,1].mean(3,keepdims=True)-mat(name))),
                    mean_delta=(z[...,1]-mat(name)).mean(),rms=np.sqrt(np.mean((z[...,1]-mat(name))**2))))
            else:measured=val0;half=std=twice=val
            base=lab.loc[lab.index.repeat(R)].reset_index(drop=True)
            base['rep']=np.tile(np.arange(R),len(lab))
            base['noise']=name;base['m']=m
            base['G0']=bcast(gap(val0)).ravel();base['G']=bcast(gap(val)).ravel()
            g0=gap(measured);L=gap(local)-gap(local0);F=gap(match)-gap(match0)
            p={'cal_local':(g0,g0+L),'cal_match':(g0,g0+F),'point_local':(g0,gap(measured+(local-local0))),
               'raw_local':(gap(local0),gap(local)),'reuse':(g0,g0),'raw_match':(gap(match0),gap(match))}
            g=metrics(base,{k:(bcast(a).ravel(),bcast(b).ravel()) for k,(a,b) in p.items()})
            perf.append(table(g,['noise','m','method']))
            allg.append(table(g,['s','noise','m','method']))
            if not m:g.to_csv(D/('diagnostic_'+name+'.csv'),index=False)
            if name=='detuned':continue
            def take(arr,ind):return np.take_along_axis(expand(arr),ind,axis=-1)
            def top2(arr):return np.sort(np.argsort(-expand(arr),axis=-1,kind='stable')[...,:2],axis=-1)
            candidates={
              'cal_local':(top2(measured+(local-local0)),std,1.,True),
              'cal_match':(top2(measured+(match-match0)),std,1.,True),
              'reuse2':(top2(measured),std,1.,True),
              'fresh':(np.arange(8),half,.5,False),
              'grid2x':(np.arange(8),std,1.,False),
              'short2':(np.arange(2),twice,2.,False),
              'raw_local':(top2(local),twice,2.,False),
              'raw_match':(top2(match),twice,2.,False),
              'reuse1':(top2(measured),expand(measured),0.,True),
              'one_local':(top2(measured+(local-local0)),measured+(local-local0),0.,True)}
            for method,(ind,obs,frac,charge) in candidates.items():
                ind=np.broadcast_to(ind,shape[:-1]+(ind.shape[-1],))
                pick=np.take_along_axis(ind,take(obs,ind).argmax(-1)[...,None],axis=-1)
                regret=expand(val).max(-1)-take(val,pick)[...,0]
                oracle=expand(val).max(-1)-take(val,ind).max(-1)
                total=m*((2 if charge else 0)+frac*ind.shape[-1])
                pulse=m*((time.sum()/4 if charge else 0)+frac*time[ind].sum(-1))
                if method not in ('reuse1','one_local','grid2x'):assert total==4*m
                r=base[['s','n','f','q','d','rep','noise','m']].copy()
                r['method']=method;r['regret']=regret.ravel();r['oracle']=oracle.ravel()
                r['pick']=pick.ravel()+1;r['hit']=(regret.ravel()<1e-12).astype(int);r['shots']=total;r['pulse']=pulse.ravel()
                calls.append(r)
    pd.DataFrame(audit).to_csv(D/'sampling_checks.csv',index=False)
    pd.concat(allg,ignore_index=True).to_csv(D/'stress_graph.csv',index=False)
    c=pd.concat(perf,ignore_index=True);c.to_csv(D/'stress_flips.csv',index=False)
    print(c.query("method in ['cal_local','raw_local','cal_match','point_local']").round(5).to_string(index=False))
    h=pd.concat(calls,ignore_index=True);h.to_csv(D/'decisions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    run=h.groupby(['noise','m','method'])[['regret','oracle','hit','shots','pulse']].mean().reset_index()
    run.to_csv(D/'budget.csv',index=False)
    print(run.query("noise=='noisy'").round(7).to_string(index=False))
    G=h.query("noise=='noisy' and m==4096").groupby(['n','f','s','method']).regret.mean().unstack().reset_index()
    G.to_csv(D/'budget_graph.csv',index=False)
    def devicefunc(t,j):
        return [(t[k]-t.cal_local).values[j].mean(1) for k in ['fresh','cal_match']]
    vals=cleanboot()+bootstrap(G,devicefunc,9122902)
    a=pd.DataFrame(vals,columns=['effect','lower','upper'],index=['H1','H2','H3','H4'])
    a['passed']=a.lower>0
    a.to_csv(D/'hypotheses.csv');print(a.to_string())
    print('wins by graph vs equal grid, full matched, reuse2',[(G.cal_local<G[k]).sum() for k in ['fresh','cal_match','reuse2']])
if __name__=='__main__':device()
