"""Reconstruct summaries from the candidate scores. No curve fitting."""
from pathlib import Path
import numpy as np,pandas as pd,zipfile,hashlib,io
out=Path('derived');out.mkdir(exist_ok=True)
archives={}
for i in [8,9]:
    z=zipfile.ZipFile('archive/Stage%d_reproducibility.zip'%i)
    for line in z.read('SHA256SUMS').decode().splitlines():
        h,f=line.split('  ');assert hashlib.sha256(z.read(f)).hexdigest()==h,f
    archives[i]=z
def read(i,name):return pd.read_csv(io.BytesIO(archives[i].read('data/'+name+'.csv')))
def generate(fresh):
    global out
    out=Path('derived')/('main' if fresh else 'legacy')
    out.mkdir(exist_ok=True)
    a=read(8,'truth').query('sigma==0 and alpha in [0,1] and q in [0,4]').rename(columns={'alpha':'a'})
    if fresh:a=pd.read_csv('replication/data/scores.csv')
    b=read(9,'anchor').query('n<=12 and a in [0,1] and q in [0,4]').assign(p=5)
    c=read(9,'p3').assign(p=3)
    y=pd.concat([a.assign(batch=8),b.assign(batch=9),c.assign(batch=9)]).sort_values(['s','p','a','q','k'])
    y['fam']=y.f+2*(y.batch-8)
    assert len(y)==3840 and not y.duplicated(['s','p','a','q','k']).any()
    y.to_csv(out/'scores.csv',index=False)
    m=[]
    for batch in archives:
        for s,e in (pd.read_csv('replication/data/edges.csv') if fresh and batch==8 else read(batch,'edges')).groupby('s'):
            i=e.i.values;j=e.j.values;W=e.w.values;J=e.J.values
            n=j.max()+1;mask=W>0
            k=np.arange(1<<(n-1));cross=(((k[:,None]>>i)^(k[:,None]>>j))&1)
            q=cross@W/W.sum();physical=cross@J
            deg=np.bincount(np.r_[i[mask],j[mask]],minlength=n)
            m.append(dict(s=s,n=n,fraction_odd=np.mean(deg%2),target=q.max(),encoded=q[physical.argmax()],edge_rms=np.mean((J[mask]-W[mask])**2)**.5,tail=J[~mask].sum()/J[mask].sum(),peak=J.max(),minsep=(2*np.pi*862690/4/J.max())**(1/6)))
    m=pd.DataFrame(m);m.to_csv(out/'layout.csv',index=False)
    print('Layout audit, all 66 instances. mismatches',sum(m.target-m.encoded>1e-10));print(m.describe().round(5).to_string())
    rows=[];grid=[]
    for (s,n,f,p),u in y.groupby(['s','n','fam','p']):
        ref=m[m.s==s].target.iloc[0]
        for j in [3,4,5]:
            V=u.Q.values.reshape(2,2,8)
            S=V[:,:,:j].argmax(2);L=V[:,:,j:].argmax(2)+j
            G=V[:,:,:j].max(2)-V[:,:,j:].max(2)
            v=np.arange(2)
            def locked(t):
                ds=V[1,v,S[t]]-V[0,v,S[t]]
                dl=V[1,v,L[t]]-V[0,v,L[t]]
                return (ds-dl)[0]-(ds-dl)[1]
            d=G[:,0]-G[:,1]
            B=d[1]-d[0]
            rows.append(dict(s=s,n=n,fam=f,p=p,j=j,d0=d[0],d1=d[1],B=B,fixed0=locked(0),fixed1=locked(1),reselect=B-locked(0),any_switch=((S[0]!=S[1])|(L[0]!=L[1])).any(),phaseflip0=G[0,0]*G[0,1]<0,phaseflip1=G[1,0]*G[1,1]<0))
            if j==4:
                for a in range(2):
                    for h in range(2):
                        grid.append(dict(s=s,n=n,fam=f,p=p,a=a,q=4*h,peak=V[a,h].max(),fraction=V[a,h].max()/ref,g=G[a,h],xs=(1+S[a,h])/4,xl=(1+L[a,h])/4))
    t=pd.DataFrame(rows);t.to_csv(out/'clock.csv',index=False)
    r=t[t.j==4].copy()
    if not fresh:
        f=read(9,'contrast').sort_values('s')
        for p in (3,5):assert np.max(abs(r[r.p==p].B.values-f['p'+str(p)].values))<1e-12
    print('B at 1 us');print(r.groupby(['p','fam']).agg(N=('s','size'),pos=('B',lambda a:sum(a>0)),B=('B','mean'),fixed0=('fixed0','mean'),fixed1=('fixed1','mean'),switch=('any_switch','sum'),flip0=('phaseflip0','sum'),flip1=('phaseflip1','sum')).to_string())
    print(r.groupby('p').mean().round(6).to_string())
    print('threshold',t.groupby(['p','j']).agg(B=('B','mean'),pos=('B',lambda a:sum(a>0))).to_string())
    grid=pd.DataFrame(grid);grid.to_csv(out/'grid.csv',index=False)
    print(grid.groupby(['p','a','q']).agg(Q=('peak','mean'),ratio=('fraction','mean'),below=('peak',lambda v:sum(v<.5)),short=('g',lambda v:sum(v>0))))
    print('peak average',grid.peak.mean(), grid.fraction.mean(),sum(grid.peak<.5))
    print('B pairs',r.pivot(index='s',columns='p',values='B').mean(axis=1).gt(0).sum())
    if not fresh:return
    rng=np.random.default_rng(103112)
    v=r.pivot(index=['s','fam','n'],columns='p',values='B').reset_index()
    I=np.hstack([rng.choice(g.index,(20000,len(g))) for _,g in v.groupby(['fam','n'])])
    for h in (v[3],v[5],v[3]-v[5]):
        print('B summary mean, empirical 95% interval',h.mean(),np.quantile(h.values[I].mean(1),[.025,.975]))
    print('raw versus calibrated stats')
    g=read(9,'evaluated').query('n<=12')
    for col in ['local','cal_local','point_local','cal_match','point_match']:
        real=g.G*g.G0<0
        pred=g[col]*(g.local0 if col=='local' else g.G0)<0
        print(col,sum(pred&real),sum(pred&~real),sum(~pred&real),abs(g[col]-g.G).mean())
    assert len(g)==1920 and sum(real)==93
    print('family-by-size average gains')
    print(read(9,'clean_graph').groupby(['f','n']).gain.mean())
if __name__=='__main__':
    print('Archived reconstruction, descriptive only');generate(False)
    print('New panel plus stage nine');generate(True)
