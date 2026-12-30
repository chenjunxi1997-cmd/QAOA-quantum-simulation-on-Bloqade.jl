"""Descriptive post-hoc mechanisms only, no tuning."""
import numpy as np,pandas as pd
from pathlib import Path
D=Path('data')
def extras():
    a=pd.read_csv(D/'evaluated.csv').query("n<=12").copy()
    z=a[['s','n','f','a','q','G0']].drop_duplicates().rename(columns={'G0':'G'}).assign(d=0)
    z=pd.concat([z,a[z.columns]],ignore_index=True)
    b=z.pivot(index=['s','n','f','d'],columns=['a','q'],values='G')
    v=pd.DataFrame({str(i):b[i,0]-b[i,4] for i in [0,.5,1]})
    v['contrast']=v['1']-v['0'];v=v.reset_index()
    v.to_csv(D/'clock.csv',index=False)
    for sets in [v[v.d==0],v[v.d>0]]:
        w=sets.groupby(['s','f'])[['0','0.5','1','contrast']].mean().reset_index()
        print('alpha contrast',w.groupby('f').mean(),(w.contrast>0).groupby(w.f).sum(),w.contrast.mean())
    t=pd.read_csv(D/'times_proxy.csv')
    t['sec8']=(t.setup+t.runtime)*8/t['count']
    c=t.groupby(['n','method'])[['sec8','blocks']].median()
    c.to_csv(D/'runtime.csv');print(c)
    X=[]
    for f,u in [(0,a),(1,a[a.f==1]),(2,a[a.f==2])]:
        for m in ['local','mid','match']:
            y=u[m]-u[m+'0'];true=u.G-u.G0
            e0=u[m+'0']-u.G0;e1=u[m]-u.G
            X.append(dict(f=f,m=m,corr=e0.corr(e1),base=(e0*e0).mean(),raw=(e1*e1).mean(),
                cal=((y-true)**2).mean(),none=(true**2).mean(),term1=2*(y*true).mean(),term2=(y**2).mean(),
                slope=np.dot(y,true)/np.dot(true,true),increment_corr=y.corr(true)))
    r=pd.DataFrame(X);r.to_csv(D/'residual.csv',index=False);print(r.round(8).to_string(index=False))
    ck=pd.read_csv(D/'clean_graph.csv')
    print(ck.groupby(['n','f']).gain.agg(['mean','min','max']))
    print('graph MAE wins',sum(ck.gain>0))
if __name__=='__main__':extras()
