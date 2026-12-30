"""Descriptive algebraic decomposition added after observing clock effects. Not an intervention."""
from analyze import *
def main():
    rec=[];cl=[]
    for v in read('graphs').itertuples():
        s=v.s;m,p,z,r=basic(s);key=dict(s=s,n=v.n,panel=v.panel,f=v.f)
        assert abs(z['gold'][:,[0,1,4,5],7]-z['gold'][:,[2,3,6,7],7]).max()<1e-11
        for model,Q in [('gold',z['gold']),('AE',r['AE'])]:
            g=gap(Q).reshape(-1,2,2,2)
            a=abs(g[:,:,:,0]-g[:,:,:,1])/2
            b=abs(g[:,:,:,0]+g[:,:,:,1])/2
            assert np.min(abs(a-b))>1.e-12
            assert np.array_equal(a>b,switch(decision(Q)).reshape(-1,2,2))
            for u in [0,1]:
                a0,a1=a[:,u].T;b0,b1=b[:,u].T
                F=lambda a,b: (a>b).astype(float)
                sw=F(a1,b1)-F(a0,b0)
                c=(F(a1,b0)-F(a0,b0)+F(a1,b1)-F(a0,b1))/2
                d=sw-c
                rec.append(dict(**key,model=model,u=u,odd0=a0.mean(),odd1=a1.mean(),even0=b0.mean(),even1=b1.mean(),
                                dodd=(a1-a0).mean(),deven=(b1-b0).mean(),switchchange=sw.mean(),oddpart=c.mean(),evenpart=d.mean(),
                                remove=(sw<0).mean(),add=(sw>0).mean()))
    a=pd.DataFrame(rec)
    write(a,'gap_graph')
    for p in ['M','L','S']:
        for name in ['gold','AE']:
            for u in [0,1]:
                y=a[(a.u==u)&(a.model==name)&(a.panel==p)].set_index('s')
                cols=['odd0','odd1','even0','even1','dodd','deven','switchchange','oddpart','evenpart','remove','add']
                est,sim=primary_boot(y[cols],graphs_for(p))
                assert abs(est[6]-est[7]-est[8])<1e-14
                outrow=dict(panel=p,model=name,u=u,**dict(zip(cols,est)))
                if p=='M':
                    for col in ['dodd','deven','oddpart','evenpart']:
                        lo,hi=np.quantile(sim[:,cols.index(col)],[.025,.975])
                        outrow.update({col+'_lo':lo,col+'_hi':hi})
                cl.append(outrow)
    out0=pd.DataFrame(cl)
    write(out0,'gap_decomposition')
    print(out0.query("model=='gold'").round(6).to_string(index=False))
    q=read('methods',out)
    q=q.loc[~((q.n==0)&q.method.str.startswith('k'))].copy()
    mask=q.method.isin(['Score','Strength','Random','rawshift','corrected'])|q.method.str.startswith('k')|(q.panel=='SJ')
    q.loc[mask,['plug_mae','plug_err','plug_max']]=np.nan
    write(q,'presentation')
    y=read('serial',out)
    print(y.groupby('n').median().round(7))
    print(read('margin',out).query("panel=='M' and method=='AE'").round(6))
if __name__=='__main__':main()
