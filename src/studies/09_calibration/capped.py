"""Exploratory: new sampling stream on the same noise panel. Two hard ceilings."""
from stress import *
import pandas as pd
def generate():
    for k in ['INPUT','proxy','stress']:verify(k)
    x=pd.read_csv(D/'stress.csv').merge(pd.read_csv(D/'proxy.csv'),on=['s','n','f','d','a','q','k'],validate='one_to_one')
    m=4096
    dt=117+25*np.arange(1,9) # 0.01 us, exact integers
    cap=dt.sum()*(m//2);init=dt.sum()*(m//4)
    out=[]
    for s,b in x.groupby('s'):
        ref={};cache={}
        for d in range(5):
            J,W,z=setup(int(s),d)
            model=Sim(J,W,z)
            prob=np.stack([integrate(model,s,k,10) for k in range(1,9)],axis=1)
            for i,q in enumerate(qs):
                g=b[(b.q==q)&(b.d==d)].sort_values('k')
                truth=g.noisy.to_numpy()
                assert np.max(abs(prob[i]@model.C-truth))<1e-11
                laws=prob[i].copy()
                laws/=laws.sum(1,keepdims=True)
                def draws(count,j,R,seed):
                    r=np.random.default_rng([s+5000000,q,d,j,seed,count])
                    return (r.multinomial(count,laws[j],size=R)@model.C)/count
                if d==0:
                    ref[q]=np.stack([draws(m,j,24,0) for j in range(8)],axis=1)
                    cache[q]=g
                    continue
                panel=np.stack([draws(m//2,j,24,1) for j in range(8)],axis=1)
                methods=['cal_local','cal_match','reuse2','raw_local','raw_match']
                for rep in range(24):
                    def log(label,idx,num,dur,first,second,per):
                        assert num<=4*m and dur<=cap
                        out.append(dict(s=s,n=10,f=int(g.f.iloc[0]),q=q,d=d,rep=rep,method=label,pick=idx+1,
                            gap=truth.max()-truth[idx],shots=num,pulse=dur/100,first=first+1,second=second+1,mcheck=per))
                    log('fresh',np.argmax(panel[rep]),4*m,cap,-1,-1,m//2)
                    for method in methods:
                        cal=not method.startswith('raw')
                        if method=='reuse2':y=ref[q][rep]
                        else:
                            which=method.split('_')[1]
                            y=g[which].values
                            if cal:y=ref[q][rep]+(y-cache[q][which].values)
                        a,c=sorted(np.argsort(-y,kind='stable')[:2])
                        first=init if cal else 0
                        count=min(m if cal else 2*m,(cap-first)//(dt[a]+dt[c]))
                        # common streams across methods when count, realization and point agree
                        u,v=[draws(count,j,1,2+rep)[0] for j in (a,c)]
                        log(method,a if u>=v else c,2*count+2*m*cal,first+count*(dt[a]+dt[c]),a,c,count)
        print(s,'done',flush=True)
    save('capped',out);lock('capped',[D/'capped.csv'])
def summarize():
    verify('capped')
    x=pd.read_csv(D/'capped.csv')
    assert len(x)==27648 and max(x.shots)<=16384 and max(x.pulse)<=37601.28
    z=x.assign(hit=(x.gap<1e-12)).groupby('method')[['gap','hit','shots','pulse','mcheck']].mean()
    z.to_csv(D/'cap_mean.csv')
    print(z.to_string())
    from analysis9 import bootstrap
    v=x.groupby(['n','f','s','method']).gap.mean().unstack().reset_index()
    labels=['fresh','cal_match','raw_match','reuse2','raw_local']
    def fn(t,j):return [(t[k]-t.cal_local).values[j].mean(1) for k in labels]
    u=pd.DataFrame(bootstrap(v,fn,90909),columns=['gain','lower','upper'],index=labels)
    u.to_csv(D/'cap_compare.csv');print(u.to_string())
if __name__=='__main__':
    if len(sys.argv)>1:generate()
    summarize()
