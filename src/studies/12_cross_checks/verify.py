"""Rebuild the tabulated evidence from the two archived projects, without new simulations."""
from pathlib import Path
import numpy as np,pandas as pd, io, zipfile,hashlib
z={k:zipfile.ZipFile('archives/Stage%d_source.zip'%k) for k in (10,11)}
z[9]=zipfile.ZipFile(io.BytesIO(z[10].read('archive/Stage9_reproducibility.zip')))
def verify():
    for k,f in z.items():
        lines=f.read('SHA256SUMS').decode().splitlines()
        for line in lines:
            h,p=line.split('  ');assert hashlib.sha256(f.read(p)).hexdigest()==h,p
        print('member hashes OK',k,len(lines))
def csv(k,p):
    return pd.read_csv(io.BytesIO(z[k].read(p+'.csv')),float_precision='round_trip')
def read(k,p):
    if k==10:return csv(10,'derived/main/'+p)
    if k==12:return csv(11,'secondary/data/'+p)
    return csv(k,'data/'+p)
def save(x,path):
    x.to_csv('checks/'+path+'.csv',index=False)
def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=5e-12)
def scan(v,labels,qs=(0,1)):
    y=v.sort_values(labels+['a','q','k'])
    out=y.iloc[::32][labels].reset_index(drop=True)
    table=y.Q.values.reshape(-1,2,2,8)
    expected=np.array([(a,q,k) for a in range(2) for q in qs for k in range(1,9)])
    assert np.all(y[['a','q','k']].to_numpy().reshape(-1,32,3)==expected)
    S=table[:,:,:,:4].max(3);L=table[:,:,:,4:].max(3)
    G=S-L
    for j in (0,1):
        a,b=G[:,j,:].T
        out['A%d'%j]=(a+b)/2;out['H%d'%j]=(a-b)/2
        out['flip%d'%j]=((a>=0)!=(b>=0)).astype(int)
        assert np.all(abs(G)>1e-12)
        assert np.array_equal(out['flip%d'%j],abs(a-b)>abs(a+b))
        out['mean_peak%d'%j]=table[:,j].max(2).mean(1)
        # Reuse the sector selected at the opposite sign, reoptimize x inside it.
        proxy=out['flip%d'%j]*abs(out['H%d'%j])
        feasible=np.where((G[:,j,::-1]>=0),S[:,j],L[:,j])
        close(proxy,(table[:,j].max(2)-feasible).mean(1))
        out['sectorloss%d'%j]=proxy
    out['B']=2*(out.H1-out.H0);out['drop']=out.flip0-out.flip1
    return out,table
def timing(k):
    if k==10:
        c,u=scan(read(10,'scores'),['s','p'],qs=(0,4))
        v=read(10,'clock').query('j==4').sort_values(['s','p'])
        close(c.B,v.B);c['tail']=np.where(c.p==3,'p3','random')
    else:
        c,u=scan(read(k,'nominal'),['s','tail'])
        v=read(k,'timing').sort_values(['s','tail'])
        close(c.B,v.B)
        for t in ['A0','H0','A1','H1','flip0','flip1']:close(c[t],v[t])
        c=c.merge(read(k,'graphs'),on='s',how='left',sort=False)
        close(u[c['tail']=='p3'],u[c['tail']=='0'])
    return c,u
def summarize(c):
    summary=[]
    for key,g in c.groupby(['panel','tail']):
        summary.append(dict(panel=key[0],tail=key[1],n=len(g),meanB=g.B.mean(),pos=(g.B>0).sum(),before=g.flip0.sum(),after=g.flip1.sum(),
            peak0=g.mean_peak0.mean(),peak1=g.mean_peak1.mean(),peak_up=(g.mean_peak1>g.mean_peak0).sum(),loss0=g.sectorloss0.mean(),loss1=g.sectorloss1.mean(),
            resolved=((g.flip0==1)&(g.flip1==0)).sum(),new=((g.flip0==0)&(g.flip1==1)).sum(),
            A0=abs(g.A0).mean(),A1=abs(g.A1).mean(),H0=abs(g.H0).mean(),H1=abs(g.H1).mean()))
    return pd.DataFrame(summary)
def device(k,c,u):
    y=read(k,'device')
    if k==11:y=pd.concat([y]+[read(k,t) for t in ['low','mix','prep']])
    v,q=scan(y,['s','tail','d','model'])
    loc=c.reset_index()[['s','tail','index']];m=v.merge(loc,on=['s','tail'],how='left',sort=False,validate='many_to_one')
    assert m['index'].notna().all()
    ref=u[m['index'].values].argmax(3)
    peak=q.max(3);gain=peak-np.take_along_axis(q,ref[:,:,:,None],axis=-1).squeeze(3)
    v['peak']=peak.mean((1,2));v['loss']=gain.mean((1,2))
    t=read(k,'sensitivity')
    if k==11:t=pd.concat([t,read(k,'factorial').query("model!='area'")])
    t=t.sort_values(['s','tail','d','model'])
    for a in ['B','flip0','flip1']+(['peak','loss'] if k==11 else []):close(v[a],t[a])
    return v
def opt(k):
    u=read(k,'search')
    assert abs(u.norm-1).max()<2.e-10
    v=read(k,'graphs').set_index('s')
    for s,ed in read(k,'edges').groupby('s'):
        n=int(v.loc[s,'n'])
        assert ed.loc[ed.w>0,'J'].min()>ed.loc[ed.w==0,'J'].max()
        bits=(np.arange(1<<(n-1))[:,None]>>np.arange(n))&1
        exact=((bits[:,ed.i.to_numpy()]!=bits[:,ed.j.to_numpy()])@ed.w.values).max()/ed.w.sum()
        close(exact,v.loc[s,'opt'])
    print(k,'checked graph optima',len(v))

    assert np.allclose(u[['g1','g2','g3','g4','g5']].sum(axis=1),2500) and np.allclose(u[['b1','b2','b3','b4','b5']].sum(axis=1),570)
    N=0;rows=[]
    for (s,r),run in u.groupby(['s','regime']):
        zz=[]
        for q,a in run.groupby('q'):
            pilots=a[a.arm=='pilot']
            assert len(pilots)==8
            win=pilots.loc[pilots.Q.idxmax()];w='S' if win.g1<=1000 else 'L'
            traj=a[a.arm==w];free=a[a.arm=='U']
            assert len(traj)==len(free)==64
            assert np.array_equal(traj.iloc[:,5:15].values,free.iloc[:,5:15].values)
            assert np.array_equal(traj.Q,free.Q)
            N+=1
            def pick(*keys):
                return max(win.Q,a[a.arm.isin(keys)].Q.max())
            assert (free.g1.le(1000)==(w=='S')).all()
            short=max(pilots.loc[pilots.g1<=1000,'Q'].max(),a.loc[a.arm=='S','Q'].max())
            zz.append([pick('S','L'),pick(w),pick('U'),pick('S32','L32'),short,win.Q])
        rows.append([s,r,*np.max(zz,axis=0)])
    m=pd.DataFrame(rows,columns=['s','regime','full','screen','free','half','always','pilot'])
    t=read(k,'optimization').sort_values(['s','regime'])
    close(t.opt,v.loc[m.s,'opt'])
    for a in ('full','screen','free','half','always','pilot'):
        close(t[a],m[a])
        close(t['r_'+a],m[a].values/t.opt.values)
        close(t['loss_'+a],(m.full.values-m[a].values)/t.opt.values)
    print(k,'trajectory pairs with identical proposals and scores',N,'records',len(u))
    return t
def audit_H(g):
    stats=read(9,'hypotheses').set_index('Unnamed: 0')
    v=g.assign(raw=(g.local0*g.local<0),cal=(g.G0*g.cal_local<0),
        truth=(g.G*g.G0<0),gain=abs(g.G-g.G0)-abs(g.G-g.cal_local))
    y=v.groupby(['n','f','s']).gain.mean().to_frame()
    for prefix,key in [('raw_','raw'),('','cal')]:
        for tag,test in [('tp',v.truth&v[key]),('fp',~v.truth&v[key]),('fn',v.truth&~v[key])]:
            y[prefix+tag]=test.groupby([g.n,g.f,g.s]).sum()
    y=y.reset_index()
    old=read(9,'clean_graph')
    close(y[old.columns].values,old.values)
    h=pd.read_csv(io.BytesIO(z[9].read('data/decisions.csv.gz')),compression='gzip',float_precision='round_trip')
    b=h.query("noise=='noisy' and m==4096").groupby(['n','f','s','method']).regret.mean().unstack().reset_index()
    close(b.values,read(9,'budget_graph').values)
    for x,seed in [(y,9122901),(b,9122902)]:
        rng=np.random.default_rng(seed)
        J=np.hstack([rng.choice(a.index,(20000,len(a))) for _,a in x.groupby(['n','f'])])
        def summarize(j):
            def col(k):return x[k].values[j].mean(1)
            def f1(p):
                t=2*col(p+'tp')
                return np.divide(t,t+col(p+'fp')+col(p+'fn'),out=np.zeros_like(t),where=(t+col(p+'fp')+col(p+'fn'))>0)
            if x is y:return {'H1':f1('')-f1('raw_'),'H2':col('gain')}
            return {'H3':col('fresh')-col('cal_local'),'H4':col('cal_match')-col('cal_local')}
        vals=summarize(np.arange(len(x))[None,:])
        for k,r in summarize(J).items():
            new=[vals[k][0],*np.quantile(r,[.00625,.99375])]
            close(new,stats.loc[k,['effect','lower','upper']].to_numpy(dtype=float))
            print(k,'checked',new)

def geometry():
    g=read(9,'evaluated').query("panel=='primary'")
    assert len(g)==1920
    audit_H(g)
    res=[]
    for f,v in g.groupby('f'):
        d=v.G-v.G0;pred=v.local-v.local0
        res.append(dict(f=f,reuse=abs(d).mean(),corrected=abs(pred-d).mean(),twocross=2*(pred*d).mean(),sq=(pred**2).mean(),corr=d.corr(pred)))
    save(pd.DataFrame(res),'increments');print(pd.DataFrame(res).to_string(index=False))
    for model in ['local','cal_local','point_local','cal_match']:
        r=g.G*g.G0<0;p=g[model]*(g.local0 if model=='local' else g.G0)<0
        counts=((p&r).sum(),(p&~r).sum(),(~p&r).sum()); print(model,counts)
        a=read(9,'performance').query("panel=='primary' and method==@model").iloc[0]
        close(counts,[a.tp,a.fp,a.fn])
    print('geometry flips',r.sum(),g[r].s.nunique())
    save(read(9,'hypotheses').rename(columns={'Unnamed: 0':'name'}),'H')
    save(read(11,'intervals').query("kind=='primary'").sort_values("name"),'T')
def bootstrap(c,v,t):
    g=read(11,'graphs').sort_values(['f','n','s']).reset_index(drop=True)
    rng=np.random.default_rng(110239)
    I=np.hstack([rng.choice(a.index,(20000,len(a))) for _,a in g.groupby(['f','n'])])
    b=c.pivot(index='s',columns='tail',values='B')
    X=[b.p3-b['1'],v[(v.model=='area')&(v['tail']=='p3')].groupby('s')['drop'].mean()]
    X.extend(t[t.regime==r].set_index('s').loss_screen for r in ['ideal3','device3'])
    a=read(11,'intervals').set_index('name')
    for j,x in enumerate(X):
        obs=x.reindex(g.s).values
        stat=[obs.mean(),*np.quantile(obs[I].mean(1),[.00625,.99375])]
        print(j+1,stat)
        close(stat,a.loc['T'+str(j+1),['mean','lo','hi']].values.astype(float))
    for outcome in ['peak','loss','B']:
        yy=v[v['tail']=='p3'].groupby(['s','model'])[outcome].mean().unstack()
        d=(yy.area-yy.prep-yy.mix+yy.low).reindex(g.s).values
        stat=[d.mean(),*np.quantile(d[I].mean(1),[.025,.975])]
        print(outcome,'interaction',stat)
        f=read(11,'factor_intervals').set_index('name')
        close(stat,f.loc['p3_'+outcome+'_interaction',['mean','lo','hi']].values.astype(float))
def fixed_pairs():
    y=pd.concat([read(11,t) for t in ['device','low','mix','prep']])
    def piv(z):
        d=z.pivot(index=['s','tail','d','a','q','k'],columns='model',values='Q')
        assert len(d)==60*2*2*2*2*8 and not d.isna().any().any()
        return d
    q=piv(y[y.model.isin(['area','low','prep','mix'])])
    peak=q.groupby(level=['s','tail','d','a','q']).max()
    def effect(q,label):
        out=q.copy()
        out['mix_at_low']=q.mix-q.low
        out['mix_at_full']=q.area-q.prep
        out['interaction']=out.mix_at_full-out.mix_at_low
        g=out.groupby(['s','tail']).mean()
        assert len(g)==120
        count=out.groupby('tail').interaction.agg(['min','max',lambda t:(t<0).sum()])
        print(label,g.groupby('tail').mean().to_string(),count.to_string(),sep='\n')
        m=g.groupby('tail').mean()
        m['positive_graphs']=g.groupby('tail').interaction.apply(lambda t:(t>0).sum())
        m['negative_cases']=count.iloc[:,-1]
        m['analysis']=label
        save(g.reset_index(),label+'_by_graph')
        return m
    e1=effect(q,'fixed');e2=effect(peak,'peak')
    close(e2.loc['p3','interaction'],0.07976111143955937)
    save(pd.concat([e1,e2]).reset_index(),'joint')
    save(q.groupby(['tail','k']).mean().reset_index(),'fixed_by_duration')

if __name__=='__main__':
    Path('checks').mkdir(exist_ok=True)
    verify()
    allc=[];groups=[]
    for k,tag in [(10,'reference'),(11,'matched'),(12,'cubic')]:
        c,u=timing(k)
        allc.append(c.assign(panel=tag))
        groups.append(set(c.s))
        if k==10:continue
        v=device(k,c,u);t=opt(k)
        save(v.groupby(['tail','model']).agg(B=('B','mean'),before=('flip0','sum'),after=('flip1','sum'),peak=('peak','mean'),loss=('loss','mean')).reset_index(),tag+'_device')
        save(t.groupby('regime').agg(pilot=('r_pilot','mean'),full=('r_full','mean'),screen=('r_screen','mean'),always=('r_always','mean'),half=('r_half','mean'),free=('r_free','mean'),lost=('loss_screen',lambda v:(v>1e-12).sum()),loss=('loss_screen','mean'),worst=('loss_screen','max')).reset_index(),tag+'_search')
        if k==11:bootstrap(c,v,t)
    assert sum(map(len,groups))==len(set.union(*groups))==152
    m=summarize(pd.concat(allc))
    print(m.to_string(index=False));save(m,'timing')
    fixed_pairs()
    geometry()
    print('OK')

