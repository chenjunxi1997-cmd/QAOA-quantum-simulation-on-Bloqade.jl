from design import verify,D
import pandas as pd,numpy as np,sys
from pathlib import Path
from math import factorial
out=Path('summary');out.mkdir(exist_ok=True)
def write(t,n):
    t.to_csv(out/(n+'.csv'),index=False)
def read(n):return pd.read_csv(D/(n+'.csv'),float_precision='round_trip')
keys='s n f case a q k'.split()
def load(k):
    for j in ('coef','ref'):verify(k+j)
    return read(k+'coef').merge(read(k+'ref'),on=keys,validate='one_to_one',suffixes=['_p','_r'])
def endpoints(z):
    rows=[]
    for endpoint,r in [('Z',-.5),('F',.5)]:
        w=z[keys].copy();w['end']=endpoint
        w['pred']=z[['c%d'%k for k in range(9)]].values@(r**np.arange(9))
        U=z.theta*.5**9
        w['ub']=U*(1+.5*U)+abs(z[['h%d'%k for k in range(9,17)]].values)@(.5**np.arange(9,17))
        w['spectral']=.5*(z.diam/6)**9/factorial(9)
        w['radius']=np.minimum(w.ub,w.spectral)+1e-10
        w['truth']=z[endpoint];w['error']=abs(w.pred-w.truth)
        assert np.all(w.error<=w.radius)
        rows.append(w)
    return pd.concat(rows,ignore_index=True)
def gaps(d):
    return d[...,:4].max(-1)-d[...,4:].max(-1)
def sw(h):
    return (h[...,0]>=0)!=(h[...,1]>=0)
def sectors(r):
    rows=[]
    for (s,n,f,c,a,t),x in r.groupby(['s','n','f','case','a','end']):
        y=x.sort_values(['q','k'])
        if len(y)<16:continue
        assert np.array_equal(y.k.values,np.tile(np.arange(1,9),2))
        u,v,w=[y[t].values.reshape(2,8) for t in ['truth','pred','radius']]
        lo=v-w;hi=v+w
        gl=lo[:,:4].max(1)-hi[:,4:].max(1)
        gu=hi[:,:4].max(1)-lo[:,4:].max(1)
        g=gaps(u);gp=gaps(v)
        resolved=(gl>=0)|(gu<0)
        assert (gl<=g).all() and (gu>=g).all()
        best=u.argmax(1);b=v.argmax(1)
        peak=lo[np.arange(2),b]>np.where(np.arange(8)==b[:,None],-np.inf,hi).max(1)
        assert (peak<=(b==best)).all()
        rows.append(dict(s=s,n=n,f=f,case=c,a=a,end=t,gplus=g[0],gminus=g[1],A=g.mean(),H=(g[0]-g[1])/2,
           actual_switch=int(sw(g)),pred_switch=int(sw(gp)),cert_switch=int(resolved.all()),sector_cert=resolved.sum(),sector_bad=((g>=0)!=(gp>=0)).sum(),
           peak_cert=peak.sum(),peak_bad=(best!=b).sum(),plus_index=best[0]+1,minus_index=best[1]+1,
           loss=(u.max(1)-u[np.arange(2),b]).mean(),response_low=gl[0]-gu[1],response_hi=gu[0]-gl[1]))
    return pd.DataFrame(rows)
def analyzeM():
    z=load('M');r=endpoints(z);write(r,'endpoints')
    print('norm discrepancy',z.norm_p.max(),z.norm_r.max())
    print('rect collapse',abs(z[z.case=='R'].Z-z[z.case=='R']['T']).max())
    assert abs(z[z.case=='R'].Z-z[z.case=='R']['T']).max()<1e-10
    m=r.groupby('case').agg(N=('error','size'),mae=('error','mean'),mx=('error','max'),bound=('radius','max'),median=('radius','median')).reset_index()
    write(m,'score');print(m.to_string(index=False))
    h=sectors(r);write(h,'sectors')
    assert not ((h.cert_switch==1)&(h.pred_switch!=h.actual_switch)).any()
    w=h.groupby('case').agg(count=('s','size'),cert=('cert_switch','sum'),sectors=('sector_cert','sum'),wrong=('sector_bad','sum'),peak=('peak_cert','sum'),pbad=('peak_bad','sum')).reset_index()
    write(w,'coverage');print(w.to_string(index=False))
    rows=[]
    for (s,n,f,c),d in z.groupby(['s','n','f','case']):
        d=d.sort_values(['a','q','k'])
        row=dict(s=s,n=n,f=f,case=c)
        for k in ['Z','F','T','P']:
            y=d[k].values.reshape(2,2,8)
            g=gaps(y)
            row[k]=(g[1,0]-g[1,1])-(g[0,0]-g[0,1])
            for i in [0,1]:
                row[k+str(i)]=int(sw(g)[i])
        for p,q in ['ZF','TZ','TP','PZ','TF']:
            row[p+q]=row[p]-row[q]
            row['delta'+p+q]=abs(d[p]-d[q]).mean()
        assert abs(row['TF']-row['TP']-row['PZ']-row['ZF'])<1e-12
        u=h[(h.s==s)&(h.case==c)].set_index(['end','a'])
        row['diff_lo']=u.loc[('Z',1),'response_low']-u.loc[('Z',0),'response_hi']-u.loc[('F',1),'response_hi']+u.loc[('F',0),'response_low']
        row['diff_hi']=u.loc[('Z',1),'response_hi']-u.loc[('Z',0),'response_low']-u.loc[('F',1),'response_low']+u.loc[('F',0),'response_hi']
        assert row['diff_lo']<=row['ZF']<=row['diff_hi']
        rows.append(row)
    u=pd.DataFrame(rows);write(u,'contrasts')
    summary=u.groupby('case').agg(count=('s','size'),T=('T','mean'),P=('P','mean'),Z=('Z','mean'),F=('F','mean'),TF=('TF','mean'),TP=('TP','mean'),PZ=('PZ','mean'),ZF=('ZF','mean'),ZFpos=('ZF',lambda t:(t>0).sum()),ZFcert=('diff_lo',lambda t:(t>0).sum()),deltaTZ=('deltaTZ','mean'),deltaPZ=('deltaPZ','mean'),deltaZF=('deltaZF','mean')).reset_index()
    write(summary,'physical');print(summary.round(6).to_string(index=False))
    y=u.groupby('case')[['T0','T1','P0','P1','Z0','Z1','F0','F1']].sum().reset_index()
    print(y.to_string(index=False));write(y,'switches')
    e=r[r.case.isin(['LJ','SJ'])].groupby(['s','n','f']).error.mean().rename('mae')
    b=u[u.case.isin(['LJ','SJ'])].groupby(['s','n','f']).ZF.mean().rename('delta')
    d=pd.concat([e,b],axis=1).reset_index().sort_values('s').reset_index(drop=True)
    assert len(d)==30;write(d,'graphs')
    rng=np.random.default_rng(140301)
    idx=np.hstack([rng.choice(a.index,(20000,len(a))) for _,a in d.groupby(['n','f'])])
    tests=[]
    for n,key in zip(['P1','P2'],['mae','delta']):
        a=d[key].values
        l,h=np.quantile(a[idx].mean(1),[.0125,.9875])
        tests.append(dict(test=n,estimate=a.mean(),lo=l,hi=h,passed=(h<1e-5 if n=='P1' else l>0)))
    tests=pd.DataFrame(tests);print(tests.to_string(index=False));write(tests,'tests')
    # Prediction assuming no knowledge of perturbations, paired outcomes
    rows=[]
    for case in ['LP','LD','LA','LJ','SJ']:
        sub=r[r.case==case]
        for (s,n,f,a,t),y in sub.groupby(['s','n','f','a','end']):
            v=r[(r.s==s)&(r.a==a)&(r.end==t)&(r.case==case[0])].sort_values(['q','k'])
            pred=v.pred.values.reshape(2,8)
            tru=y.sort_values(['q','k']).truth.values.reshape(2,8)
            nom=v.truth.values.reshape(2,8)
            regret=tru.max(1)-tru[np.arange(2),pred.argmax(1)]
            rows.append(dict(s=s,n=n,f=f,case=case,a=a,end=t,mae=abs(pred-tru).mean(),drift=abs(nom-tru).mean(),
            bad_sector=np.sum((gaps(pred)>=0)!=(gaps(tru)>=0)),bad_switch=int(sw(gaps(pred))!=sw(gaps(tru))),
            bad_peak=np.sum(pred.argmax(1)!=tru.argmax(1)),regret=regret.mean(),max_loss=regret.max(),
            exceeds=np.sum(abs(pred-tru)>v.radius.values.reshape(2,8))))
    o=pd.DataFrame(rows);write(o,'transfer')
    agg=o.groupby(['case','n']).agg(rows=('s','size'),mae=('mae','mean'),badsec=('bad_sector','sum'),badsw=('bad_switch','sum'),badpeak=('bad_peak','sum'),loss=('regret','mean'),worst=('max_loss','max'),outside=('exceeds','sum')).reset_index()
    write(agg,'unknown');print(agg.round(7).to_string(index=False))
def analyzeL():
    z=pd.concat([load('E'),load('L')],ignore_index=True)
    assert not z.duplicated(keys).any()
    w=endpoints(z);write(w,'large')
    h=sectors(w);write(h,'large_sectors')
    print('norm',z.norm_p.max(),z.norm_r.max())
    print(w.groupby('n').agg(cnt=('s','size'),mae=('error','mean'),mx=('error','max'),bound=('radius','max')).to_string())
    print(h.to_string(index=False))
if __name__=='__main__':
    for t in ['PLAN','engine','input']:verify(t)
    if 'M' in sys.argv:analyzeM()
    if 'L' in sys.argv:analyzeL()
