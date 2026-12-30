from analyze import *
def budget():
    for k in ['PLAN','engine','input','Mcoef','Mref','bench','timing2']:verify(k)
    timing=read('times2');scan=read('scan2')
    assert len(scan)==4760 and len(timing)==210
    perf=timing.groupby(['method','s'])[['prefix','cpu','wall','calls']].median().reset_index()
    perf['total']=perf.cpu+perf.prefix
    write(perf,'runtime2')
    print(perf.groupby('method')[['prefix','cpu','wall','calls','total']].mean().to_string())
    key=['s','a','q','u']
    n=['y%d'%k for k in range(1,9)];err=['e%d'%k for k in range(1,9)]
    val=scan.query("method=='direct'").sort_values(key)
    truth=val[n].values
    ref=read('Mref').query("case=='LJ' and n==10")
    for t,col in [(0,'Z'),(1,'F')]:
        x=val[val.u==t]
        z=ref[ref.s.isin(x.s)].sort_values(['s','a','q','k'])[col].values.reshape(-1,8)
        assert np.max(abs(z-x[n].values))<1e-10
    rows=[]
    for mode in ['adaptive','M8','C4','C7','direct','C5','C6']:
        z=scan[scan.method==mode].sort_values(key)
        assert (z[key].values==val[key].values).all()
        w=z[n].values;y=z[err].values
        if mode in ['adaptive','M8']:assert np.max(abs(w-truth)-y)<1e-10
        x=z[key+['m','calls','unresolved']].copy()
        x['mode']=mode;x['err']=abs(w-truth).mean(1);x['worst']=abs(w-truth).max(1)
        x['bad']=((gaps(w)>=0)!=(gaps(truth)>=0)).astype(int)
        x['bad_peak']=(w.argmax(1)!=truth.argmax(1)).astype(int)
        x['loss']=truth.max(1)-truth[np.arange(len(w)),w.argmax(1)]
        x['miss']=((x.bad>0)|(x.worst>1e-4)).astype(int)
        rows.append(x)
    w=pd.concat(rows)
    write(w,'bench_rows2')
    m=w.groupby(['mode','s']).agg(mae=('err','mean'),mx=('worst','max'),sector=('bad','sum'),peak=('bad_peak','sum'),loss=('loss','mean'),miss=('miss','sum'),uc=('unresolved','sum')).reset_index()
    m=m.merge(perf,left_on=['s','mode'],right_on=['s','method'],validate='one_to_one')
    write(m,'bench_graph2')
    a=m.groupby('mode').agg(mae=('mae','mean'),mx=('mx','max'),sector=('sector','sum'),peak=('peak','sum'),loss=('loss','mean'),miss=('miss','sum'),unresolved=('uc','sum'),cpu=('cpu','mean'),total=('total','mean'),calls=('calls','mean'),passed=('miss',lambda z:(z==0).sum())).reset_index()
    print(a.to_string(index=False));write(a,'bench2')
    wide=m.pivot(index='s',columns='mode',values='cpu')
    print('adaptive faster than', (wide.gt(wide.adaptive,axis=0)).sum().to_dict())
    print('degree counts',w[w['mode']=='adaptive'].query("u==0").m.value_counts().to_dict())
    rows=[]
    for t in ['M8','C4','C7','direct','C5','C6']:
        y=wide[t];b=wide.adaptive
        rows.append(dict(method=t,mean_ratio=b.mean()/y.mean(),median_ratio=(b/y).median(),faster=(b<y).sum(),low=(b/y).min(),high=(b/y).max()))
    write(pd.DataFrame(rows),'ratios2')
    print(pd.DataFrame(rows))
if __name__=='__main__':budget()
