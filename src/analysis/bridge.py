"""Exploratory cross-check, using only existing tables. Never pool panels."""
from reuse import *
import hashlib
def run():
    z={i:zipfile.ZipFile('archive/Stage%d_source.zip'%i) for i in (11,13,14,15)}
    for t in [archive,*z.values()]:
        for row in t.read('SHA256SUMS').decode().splitlines():
            h,f=row.split('  ')
            assert hashlib.sha256(t.read(f)).hexdigest()==h,f
    def rc(i,f):return pd.read_csv(z[i].open(f+'.csv'),float_precision='round_trip')
    res=[]
    def add(panel,r,Y):
        assert np.max(abs(Y[:,:,0,:,7]-Y[:,:,1,:,7]))<1e-10
        assert np.max(Y)<1 and np.min(Y)>0
        v=compute(Y,4)
        g=Y[...,:4].max(-1)-Y[...,4:].max(-1)
        for u in range(2):
            for a in range(2):
                res.append(dict(sample=panel,s=r.s,n=r.n,f=r.f,fields=len(Y),u=u,clock=a,
                   contrast=np.mean((g[:,u,1,0]-g[:,u,1,1])-(g[:,u,0,0]-g[:,u,0,1])),
                   **{k:t[:,u,a].mean() for k,t in v.items()}))
    def score(y,keys):
        y=y.sort_values(keys+['a','q','k'])
        assert np.array_equal(y[['a','q','k']].to_numpy(),[[a,q,k] for u in range(2) for a in range(2) for q in range(2) for k in range(1,9)])
        return y.Q.to_numpy().reshape(1,2,2,2,8)
    d=rc(11,'data/nominal');d=d[d['tail'].isin(['0','1'])]
    for r in rc(11,'data/graphs').itertuples():
        add('R',r,score(d[d.s==r.s],['tail']))
    d=rc(13,'data/ref');d=d[d.u.isin([0,1])].rename(columns={'truth':'Q'})
    for r in rc(13,'data/graphs').itertuples():
        add('D'+r.panel,r,score(d[d.s==r.s],['u']))
    d=rc(14,'data/Mref')
    for r in rc(14,'data/graphs').query("panel=='M'").itertuples():
        dd=d[d.s==r.s]
        for c in sorted(dd.case.unique()):
            y=dd[dd.case==c].melt(id_vars=['a','q','k'],value_vars=['Z','F'],value_name='Q')
            y['u']=(y.variable=='F').astype(int)
            add('W'+c,r,score(y,['u']))
    for root in ['','holdout/']:
        for r in rc(15,root+'data/graphs').itertuples():
            fn='holdout/data/check_' if root else 'data/truth_'
            with np.load(io.BytesIO(z[15].read(fn+str(r.s)+'.npz'))) as F:
                Y=F['values'][:,0] if root else F['truth']
            add('C'+r.panel,r,Y.reshape(-1,2,2,2,8))
    o=pd.DataFrame(res)
    o.to_csv('tables/bridge_graph.csv',index=False)
    m=o.drop(columns=['s','f']).groupby(['sample','n','u','clock']).mean().groupby(['sample','u','clock']).mean()
    m.to_csv('tables/bridge.csv')
    x=m.xs(1,level=2)
    a=x.xs(0,level=1);b=x.xs(1,level=1)
    out=pd.concat([a.switch,b.switch,a.sector,b.sector,a.pulse,b.pulse,b.peak-a.peak,a.contrast-b.contrast],axis=1)
    out.columns='sw0 sw1 r0 r1 d0 d1 peakchange contrast'.split()
    out.to_csv('tables/panels.csv')
    print(out.round(6).to_string())
    assert abs(out.loc['R','contrast']-rc(11,'data/intervals').iloc[0]['mean'])<1e-13
    assert abs(out.loc[['WLJ','WSJ'],'contrast'].mean()-rc(14,'summary/tests').iloc[1].estimate)<1e-13
    assert abs(rc(13,'summary/metrics').query("panel=='M' and model=='M8'").iloc[0].mae-5.416082123268096e-8)<1e-14
    assert rc(15,'summary/tests').query('primary').passed.sum()==2
if __name__=='__main__':run()
