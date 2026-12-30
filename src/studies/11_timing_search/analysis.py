from engine import *
from search import regimes,seedvec
graphs=read('graphs').sort_values(['f','n','s']).reset_index(drop=True)
ids=graphs.s.values
bootrng=np.random.default_rng(110239)
R=np.hstack([bootrng.choice(g.index,(20000,len(g))) for _,g in graphs.groupby(['f','n'],sort=True)])
stats=[]
def ci(name,val,primary=False):
    x=val.reindex(ids).to_numpy();assert np.isfinite(x).all()
    z=x[R].mean(1)
    lo,hi=np.quantile(z,[.00625,.99375] if primary else [.025,.975])
    stats.append(dict(name=name,kind='primary' if primary else 'descriptive',mean=x.mean(),lo=lo,hi=hi,positive=(x>1e-12).sum(),negative=(x< -1e-12).sum()))
def save_df(x,k):x.to_csv(D/(k+'.csv'),index=False)
def calc(x):
    labels=['s','d','model','tail']
    v=x.sort_values(labels+['a','q','k'])
    y=v.iloc[::32][labels].reset_index(drop=True)
    params=v[['a','q','k']].to_numpy().reshape(-1,32,3)
    assert (params==np.array(tags)).all()
    Y=v.Q.to_numpy().reshape(-1,2,2,8)
    S=Y[:,:,:,:4].max(3);L=Y[:,:,:,4:].max(3)
    G=S-L
    for a in range(2):
        y['A'+str(a)]=G[:,a].mean(1)
        y['H'+str(a)]=np.diff(-G[:,a],axis=1).ravel()/2
        y['flip'+str(a)]=((G[:,a,0]>=0)!=(G[:,a,1]>=0)).astype(int)
        y['absA'+str(a)]=abs(y['A'+str(a)])
        y['absH'+str(a)]=abs(y['H'+str(a)])
        for q in range(2):y['G%d%d'%(a,q)]=G[:,a,q]
    y['B']=2*(y.H1-y.H0)
    y['drop']=y.flip0-y.flip1
    y['dH']=y.absH0-y.absH1
    y['dA']=y.absA1-y.absA0
    y['pos']=(y.B>0).astype(int)
    return y.merge(graphs,on='s',validate='many_to_one')
def timing():
    m=read('nominal')
    y=calc(m);save_df(y,'timing')
    x=m.pivot(index=['s','a','q','k'],columns='tail',values='Q')
    err=abs(x['p3']-x['0']).max()
    print('split max abs error',err);assert err<1e-10
    print(y.groupby('tail').agg(B=('B','mean'),pos=('pos','sum'),before=('flip0','sum'),after=('flip1','sum'),H0=('absH0','mean'),H1=('absH1','mean'),A0=('absA0','mean'),A1=('absA1','mean')).reindex(tails).to_string())
    b=y.pivot(index='s',columns='tail',values='B')
    ci('T1',b.p3-b['1'],True)
    ci('legacy_minus_uniform5',b['random']-b['1'])
    ci('legacy_difference',b.p3-b['random'])
    print('paired B p3>5',(b.p3>b['1']).sum(),'monotone along u',(np.diff(b[['0','0.25','0.5','0.75','1']].values,axis=1)<=0).all(1).sum())
    for k in ('B','dH','dA','drop'):
        for t in ['p3','1','p4','random']:
            ci(t+'_'+k,y[y['tail']==t].set_index('s')[k])
    print(y[y['tail'].isin(['1','p3','random'])].groupby(['tail','f']).agg(B=('B','mean'),positive=('pos','sum'),before=('flip0','sum'),after=('flip1','sum')).to_string())
    return m
def sensitivity(m):
    z=read('device')
    y=calc(z)
    x=z.pivot(index=['s','d','model','tail','a','q'],columns='k',values='Q').reset_index()
    h=m[m['tail'].isin(['p3','1'])].pivot(index=['s','tail','a','q'],columns='k',values='Q').reset_index()
    h['winner']=h[list(range(1,9))].values.argmax(1);h['nomshort']=h.winner<4
    x=x.merge(h[['s','tail','a','q','winner','nomshort']],on=['s','tail','a','q'],validate='many_to_one')
    u=x[list(range(1,9))].to_numpy();r=u.argmax(1);x['peak']=u.max(1);x['reuse']=u[np.arange(len(x)),x.winner];x['loss']=x.peak-x.reuse
    x['diff']=(x.nomshort!=(r<4)).astype(int)
    k=['s','d','model','tail']
    y=y.merge(x.groupby(k)[['peak','reuse','loss','diff']].mean().reset_index(),on=k)
    save_df(y,'sensitivity')
    print(y.groupby(['tail','model']).agg(B=('B','mean'),pos=('pos','sum'),before=('flip0','sum'),after=('flip1','sum'),dH=('dH','mean'),dA=('dA','mean'),loss=('loss','mean'),change=('diff','mean'),peak=('peak','mean')).to_string())
    a=y[(y['tail']=='p3')&(y.model=='area')].groupby('s')['drop'].mean()
    ci('T2',a,True)
    for t in ['p3','1']:
        for k in ['B','drop','loss','dH','dA']:
            v=y[y['tail']==t].groupby(['s','model'])[k].mean().unstack()
            for j in ('area','slots','frozen','exact'):ci(t+'_'+k+'_'+j,v[j])
            ci(t+'_'+k+'_slots_minus_area',v.slots-v.area)
    print(y[y.model=='area'].groupby(['tail','f']).agg(B=('B','mean'),before=('flip0','sum'),after=('flip1','sum')).to_string())
def optim():
    v=read('search')
    print('opt max norm error',abs(v.norm-1).max())
    r=[]
    for (s,reg),t in v.groupby(['s','regime']):
        p,d,m=regimes[reg]
        h={'s':s,'regime':reg,'p':p}
        pilot=t[t.arm=='pilot'].Q.to_numpy().reshape(2,8)
        h['pilot']=pilot.max()
        wins=[]
        for q in (0,1):
            o=t[t.q==q]
            short=pilot[q,:4].max();long=pilot[q,4:].max()
            def peak(a):return o[o.arm==a].Q.max()
            S=max(short,peak('S'));L=max(long,peak('L'))
            H=max(short,long,peak('S32'),peak('L32'))
            U=max(short,long,peak('U'))
            h['G'+str(q)]=short-long
            h['endG'+str(q)]=S-L
            wins.append([max(S,L),S if short>=long else L,S,H,U])
        h['shortpilots']=int(h['G0']>=0)+int(h['G1']>=0)
        h['reversals']=sum(int((h['G'+str(q)]>=0)!=(h['endG'+str(q)]>=0)) for q in [0,1])
        for k,z in zip(['full','screen','always','half','free'],np.max(wins,axis=0)):h[k]=z
        r.append(h)
    y=pd.DataFrame(r).merge(graphs,on='s')
    for k in ['pilot','full','screen','always','half','free']:
        y['r_'+k]=y[k]/y.opt
        y['loss_'+k]=(y.full-y[k])/y.opt
    assert y.loss_screen.min()>-1e-12
    save_df(y,'optimization')
    print(y.groupby('regime')[[k for k in y if k.startswith('r_')]].mean().to_string())
    print(y.groupby('regime').agg(short=('shortpilots','sum'),rev=('reversals','sum'),loss=('loss_screen','mean'),maxloss=('loss_screen','max'),lost=('loss_screen',lambda v:(v>1e-10).sum()),bad=('loss_screen',lambda v:(v>.005).sum())).to_string())
    print(y.groupby(['regime','f']).agg(short=('shortpilots','sum'),r=('r_screen','mean'),full=('r_full','mean'),loss=('loss_screen','mean'),maxloss=('loss_screen','max')).to_string())
    for name,r in y.groupby('regime'):
        z=r.set_index('s')
        if name!='ideal5':ci({'ideal3':'T3','device3':'T4'}[name],z.loss_screen,True)
        for k in ['pilot','full','always','half','free']:
            ci(name+'_screen_vs_'+k,z.r_screen-z['r_'+k])
        print('worst',name,z.loss_screen.idxmax(),z.loss_screen.max())
    print('new cubic n12',y.query('f==5 and n==12').groupby('regime')[['r_pilot','r_full','r_screen','r_free']].mean())
if __name__=='__main__':
    for name in ['PLAN','engine','input','nominal','device','search','trace']:verify(name)
    m=timing();sensitivity(m);optim()
    t=pd.DataFrame(stats);save_df(t,'intervals')
    print(t[(t.kind=='primary')|t.name.str.contains('screen_vs')].to_string(index=False))

