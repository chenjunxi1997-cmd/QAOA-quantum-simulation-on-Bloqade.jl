"""Exploratory extension using the Stage 8 paired-depth convention."""
from run import *
import pandas as pd
def summary():
    z=pd.read_csv(D/'clock.csv').query("d==0")
    t=pd.read_csv(D/'p3.csv')
    v=t.Q.to_numpy().reshape(-1,2,2,8)
    d=v[...,:4].max(3)-v[...,4:].max(3)
    p3=d[:,:,0]-d[:,:,1]
    assert (t.s.values[::32]==z.s.values).all()
    z=z[['s','n','f','contrast']].rename(columns={'contrast':'p5'})
    z['p3']=p3[:,1]-p3[:,0];z['stage']=9
    a=pd.read_csv(D/'stage8_pairs.csv')
    p=a.pivot(index=['s','n','f'],columns=['p','alpha'],values='delta')
    y=pd.DataFrame({'p3':p[3,1]-p[3,0],'p5':p[5,1]-p[5,0]}).reset_index()
    y['stage']=8
    u=pd.concat([y,z],ignore_index=True);u['mean']=(u.p3+u.p5)/2
    u.to_csv(D/'contrast.csv',index=False)
    for k,g in u.groupby('stage'):
        for f,b in [('all',g),('size10/12',g[g.n<=12]),('f1',g[g.f==1]),('f2',g[g.f==2])]:
            r=b[['p3','p5','mean']]
            print(k,f,len(b),'mean',r.mean().values,'positive',(r>0).sum().values)
if __name__=='__main__':
    if len(sys.argv)>1:
        verify('INPUT')
        ans=[]
        for g in rows('graphs'):
            s,n,f=map(int,g.values())
            if n>12:continue
            J,W,_=setup(s,0)
            tags=list(product([0.,1.],[0,4],range(1,9)))
            h=np.array([params(s,3,k/4,a,q) for a,q,k in tags])
            for (a,q,k),v in zip(tags,Bank(J,W).score(h,0)[:,0]):
                ans.append(dict(s=s,n=n,f=f,a=a,q=q,k=k,Q=v))
        save('p3',ans);lock('p3',[D/'p3.csv'])
    verify('p3')
    summary()
