"""Exploratory analysis of archived score tables. All estimates resample graphs, not perturbations."""
import numpy as np,pandas as pd,zipfile,io
from pathlib import Path
src=Path('archive/Calibration_16-25.zip')
archive=zipfile.ZipFile(src)
def read(s):return pd.read_csv(archive.open(s),float_precision='round_trip')
def data(s):return dict(np.load(io.BytesIO(archive.read('data/'+s+'.npz'))))
def compute(Y,k):
    lo=Y[...,:k].max(-1);hi=Y[...,k:].max(-1)
    g=lo-hi; A=np.diff(-g,axis=-1)[...,0]/2;B=g.mean(-1)
    j=Y.argmax(-1)
    F=(j[...,0]<k)!=(j[...,1]<k)
    assert np.min(np.abs(g))>1.e-12
    assert np.array_equal(F,abs(A)>abs(B))
    oracle=Y.max(-1).mean(-1)
    one=oracle-np.maximum(lo.mean(-1),hi.mean(-1))
    straight=oracle-Y.mean(-2).max(-1)
    copy=oracle-np.take_along_axis(Y,j[...,::-1,None],axis=-1)[...,0].mean(-1)
    reuse=oracle-np.where(j[...,::-1]<k,lo,hi).mean(-1)
    assert np.max(abs(F*abs(A)-reuse))<1e-14
    assert np.max(abs(np.maximum(abs(A)-abs(B),0)/2-one))<1e-14
    assert np.min(straight-one)>-1e-14 and np.min(copy-reuse)>-1e-14
    return dict(odd=abs(A),even=abs(B),switch=F,sector=reuse,pulse=copy,common=one,index=straight,peak=oracle,
            mismatch=j[...,0]!=j[...,1],within=copy-reuse,atTie=(abs(g).min(-1)<.005))
def run():
    out=[]
    graphs=read('data/graphs.csv')
    for r in graphs.itertuples():
        e=data('exact_'+str(r.s));p=data('pred_'+str(r.s))
        gold=e['gold'].reshape(-1,2,2,2,8)
        ae=(p['main']+(e['Q0']-(4*p['base'][1]-p['base'][0])/3)).reshape(gold.shape)
        for k in range(1,8):
            m=compute(gold,k);v=compute(ae,k)
            for u in range(2):
                for a in range(2):
                    row=dict(s=r.s,n=r.n,panel=r.panel,f=r.f,k=k,u=u,clock=a)
                    row.update({name:t[:,u,a].mean() for name,t in m.items()})
                    row.update({'hat_'+name:t[:,u,a].mean() for name,t in v.items() if name in ['switch','sector','pulse']})
                    out.append(row)
    df=pd.DataFrame(out)
    df.to_csv('tables/reuse_graph.csv',index=False)
    cols=df.columns[7:]; keys=['panel','n','k','u','clock']
    by=df.groupby(keys)[cols].mean().reset_index()
    by.to_csv('tables/reuse_size.csv',index=False)
    main=by[by.panel=='M'].groupby(['k','u','clock'])[cols].mean()
    main.to_csv('tables/reuse.csv')
    X=df[(df.panel=='M')&(df.k==4)].sort_values(['s','u','clock'])
    ref=read('summary/clock_graph.csv').query("panel=='M'").sort_values(['s','u','clock'])
    for c,c2 in [('switch','sw'),('peak','peak'),('hat_switch','pred')]:
        assert np.allclose(X[c],ref[c2],atol=1.e-14,rtol=0.)
    X=X.reset_index(drop=True)
    graphs=X.iloc[::4].reset_index(drop=True)
    z=X[cols].values.reshape(50,2,2,-1)
    rng=np.random.default_rng(260031)
    w=np.zeros((20000,50))
    for _,g in graphs.groupby(['n','f']):
        i=rng.choice(g.index,(20000,len(g)))
        for j in g.index:w[:,j]=(i==j).mean(1)/10
    assert np.allclose(w.sum(1),1)
    out=[]
    for name,y in [('transfer_0',z[:,0,1]-z[:,0,0]),('transfer_1',z[:,1,1]-z[:,1,0]),('spacing_early',z[:,1,0]-z[:,0,0]),('spacing_fixed',z[:,1,1]-z[:,0,1])]:
        a,b=np.quantile(w@y,[.025,.975],axis=0)
        t=(y[:30].mean(0)+y[30:].mean(0))/2
        assert np.all(graphs.n[:30]==10) and np.all(graphs.n[30:]==12)
        for key,val,lo,hi,col in zip(cols,t,a,b,y.T):out.append([name,key,val,lo,hi,(col>1e-12).sum(),(col<-1e-12).sum()])
    u=pd.DataFrame(out,columns=['test','metric','delta','low','high','positive','negative'])
    u.to_csv('tables/reuse_contrast.csv',index=False)
    print(main.loc[4].round(6).T)
    print(u.query("test=='spacing_fixed'").round(6).to_string(index=False))
    print(main[['switch','sector']].unstack([1,2]).round(4))
if __name__=='__main__':run()
