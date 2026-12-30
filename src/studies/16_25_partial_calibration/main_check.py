# Early check of the locked main tables while disjoint scale samples finish.
from analyze import *
if __name__=='__main__':
    for t in ['PLAN','analysis','predM','exactM','masksM']:verify(t)
    a=[];reg=[];b=[];c=[];tm=[]
    for v in graphs_for('M').itertuples():
        s=v.s
        m,p,z,r=basic(s);key=dict(s=s,n=v.n,panel=v.panel,f=v.f)
        c.append(dict(**key,**calculations(s,m,p,z,r)))
        detail(key,r,z,a,reg,b);tm.append(timing(key,m,p,z))
    a=pd.DataFrame(a);b=pd.DataFrame(b);c=pd.DataFrame(c);reg=pd.DataFrame(reg);tm=pd.DataFrame(tm)
    inference(a,c)
    print(summarize(a).query("n==0").round(7).to_string(index=False))
    print(c.groupby('n').mean(numeric_only=True).T.to_string())
    print(tm.groupby('n').mean(numeric_only=True).T.to_string())
