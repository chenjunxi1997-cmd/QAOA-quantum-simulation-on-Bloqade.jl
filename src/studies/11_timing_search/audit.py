from engine import *
import os
def audit():
    for k in ['input','nominal','device','trace']:verify(k)
    x=read('nominal');t=read('search');a=read('device');g=read('graphs')
    print('n',len(g),'traces',len(t),'peak norm error',abs(t.norm-1).max())
    tr=read('timing').set_index(['s','tail'])
    y=read('optimization').set_index(['s','regime'])
    assert len(x)==len(g)*256 and len(t)==len(g)*3*528
    assert (t.groupby(['s','regime']).size()==528).all()
    # Recompute contrasts without the production reshape.
    for (s,key),h in x.groupby(['s','tail']):
        b=0
        for (a0,q),hh in h.groupby(['a','q']):
            vec=hh.sort_values('k').Q.tolist()
            b+=(2*a0-1)*(1-2*q)*(max(vec[:4])-max(vec[4:]))
        assert abs(b-tr.loc[(s,key),'B'])<1e-12
    c=t[['g'+str(j) for j in range(1,6)]].to_numpy()
    d=t[['b'+str(j) for j in range(1,6)]].to_numpy()
    assert (c.sum(1)==2500).all() and (d.sum(1)==570).all()
    assert np.all((c[:,0]>=250)&(c[:,0]<=2000))
    assert np.all((c[:,1:]==0)|(c[:,1:]>=50)) and np.all((d==0)|(d>=100))
    assert not t.duplicated(['s','q','regime','arm']+list(t.columns[5:15])).any()
    print('cross-sector searches')
    for reg,v in t[t.arm=='U'].groupby('regime'):
        count=0;changed=0
        for (s,q),h in v.groupby(['s','q']):
            if h.g1.min()<=1000<h.g1.max():count+=1
        print(reg,count,'of',len(v)//64)
    t=t.sort_values(['s','regime','q','step'])
    equal=0;diff=0
    for (s,reg),v in t.groupby(['s','regime']):
        l=y.loc[(s,reg)]
        cand={'screen':[],'always':[],'full':[],'half':[],'free':[]}
        for q,o in v.groupby('q'):
            pilots=o[o.arm=='pilot']
            for k in cand:cand[k].extend(pilots.Q if k!='always' else np.where(pilots.g1<=1000,pilots.Q,-np.inf))
            a0='S' if pilots.loc[pilots.Q.idxmax()].g1<=1000 else 'L'
            for k,sub in [('screen',[a0]),('always',['S']),('full',['S','L']),('half',['S32','L32']),('free',['U'])]:
                cand[k].extend(o[o.arm.isin(sub)].Q)
            l1=o[o.arm=='U'].iloc[:,5:15].to_numpy()
            l2=o[o.arm==a0].iloc[:,5:15].to_numpy()
            if np.array_equal(l1,l2):equal+=1
            else:diff+=1
        for k,r in cand.items():
            assert len(r)==(272 if k=='full' else 144)
            assert abs(max(r)-l[k])<1e-12,(s,reg,k,max(r),l[k])
    for name,sub in y.reset_index().groupby('regime'):
        z=(sub.screen-np.maximum(sub.always,sub.pilot))/sub.opt
        print('vs short search retaining long pilots',name,z.mean(),(sub.pilot>sub.always).sum())
    print('whole trajectories identical / different',equal,diff)
    p=t[(t.arm=='pilot')&(t.regime!='ideal5')].copy()
    i=x[(x.a==1)&(x['tail']=='p3')].assign(regime='ideal3')
    j=a[(a.d==1)&(a.a==1)&(a.model=='area')&(a['tail']=='p3')].assign(regime='device3')
    r=p.merge(pd.concat([i,j]).rename(columns={'k':'step'}),on=['s','regime','step','q'],validate='one_to_one')
    assert len(r)==32*len(g)
    print('pilot-grid max mismatch',abs(r.Q_x-r.Q_y).max())
    assert abs(r.Q_x-r.Q_y).max()<1e-12
    # Re-evaluate the exact maximum score and graph properties from edge list.
    for s,e in read('edges').groupby('s'):
        rec=g[g.s==s].iloc[0]; n=int(rec.n)
        W=np.zeros((n,n));W[e.i,e.j]=e.w;W+=W.T
        adjacency=(W>0).astype(float)
        assert np.linalg.matrix_power(np.eye(n)+adjacency,n-1).min()>0
        assert np.trace(np.linalg.matrix_power(adjacency,2*n-1))>0
        if rec.f==5:assert (adjacency.sum(1)==3).all()
        bits=1-2*((np.arange(2**n)[:,None]>>np.arange(n))&1)
        opt=.5-.5*((bits@W*bits).sum(axis=1)).min()/W.sum()
        assert abs(opt-rec.opt)<1e-12
    print('all selectors and target optima OK')
if __name__=='__main__':
    audit();os.chdir('secondary');audit()
