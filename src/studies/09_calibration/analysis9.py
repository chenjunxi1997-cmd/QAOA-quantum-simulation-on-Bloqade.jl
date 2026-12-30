from run import verify,D,lock
import numpy as np,pandas as pd,sys
keys=['s','n','f','d','a','q']
mods=['local','mid','match']
def gap(v):return v[...,:4].max(axis=-1)-v[...,4:].max(axis=-1)
def flips(a,b):return ((a>=0)!=(b>=0)).astype(int)
def prefix():
    for k in ('PLAN','INPUT','proxy','anchor'):verify(k)
    P=pd.read_csv(D/'proxy.csv')
    A=pd.read_csv(D/'anchor.csv')
    assert len(P)==19440 and len(A)==3920
    assert (P.k.values.reshape(-1,8)==np.arange(1,9)).all()
    z=P[P.d==0].merge(A,on=keys+['k'],validate='one_to_one')
    assert len(z)==len(A)
    pairs=P.query('d>0').merge(z.drop(columns='d'),on=['s','n','f','a','q','k'],suffixes=('','0'),validate='many_to_one')
    assert len(pairs)==len(P)-len(A) and (pairs.k.values.reshape(-1,8)==np.arange(1,9)).all()
    y=pairs.iloc[::8][keys].reset_index(drop=True)
    ar=lambda k:pairs[k].to_numpy().reshape(-1,8)
    base=ar('Q')
    y['G0']=gap(base)
    y['persistence']=y.G0
    y['bestS0']=base[:,:4].argmax(1);y['bestL0']=base[:,4:].argmax(1)+4
    for m in mods:
        v=ar(m);v0=ar(m+'0')
        y[m+'0']=gap(v0);y[m]=gap(v)
        y['cal_'+m]=y.G0+gap(v)-gap(v0)
        y['point_'+m]=gap(base+(v-v0))
    y.to_csv(D/'predicted.csv',index=False)
    lock('predicted',[D/'predicted.csv'])
def score(g):
    tp=g.tp.sum();fp=g.fp.sum();fn=g.fn.sum();nt=len(g)
    return dict(cases=nt,flip=tp+fn,tp=tp,fp=fp,fn=fn,prec=tp/(tp+fp) if tp+fp else np.nan,
        recall=tp/(tp+fn) if tp+fn else np.nan,F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
        mae=g.abserr.mean(),signerr=g.signerr.mean())
def table(t,groups):
    return pd.DataFrame([{**dict(zip(groups,k if isinstance(k,tuple) else [k])),**score(g)} for k,g in t.groupby(groups,sort=False)])
def metrics(y,methods):
    out=[]
    for m,(v0,v) in methods.items():
        t=y.copy()
        pred=flips(v0,v);act=flips(y.G0,y.G)
        t['method']=m;t['pred']=pred;t['truth']=act;t['tp']=pred*act;t['fp']=pred*(1-act);t['fn']=act*(1-pred)
        t['abserr']=abs(v-y.G);t['signerr']=flips(v,y.G)
        out.append(t)
    return pd.concat(out,ignore_index=True)
def clean():
    verify('predicted');verify('shift')
    y=pd.read_csv(D/'predicted.csv')
    u=pd.read_csv(D/'shift.csv')
    assert u[keys].iloc[::8].reset_index(drop=True).equals(y[keys])
    v=u.Q.to_numpy().reshape(-1,8);y['G']=gap(v)
    y['switch']=((y.bestS0!=v[:,:4].argmax(1))|(y.bestL0!=4+v[:,4:].argmax(1))).astype(int)
    y['flip']=flips(y.G0,y.G);y['panel']=np.where(y.n<=12,'primary',y.n.astype(str))
    y.to_csv(D/'evaluated.csv',index=False)
    met={'reuse':(y.G0,y.G0)}
    for m in mods:
        met[m]=(y[m+'0'],y[m]);met['known_'+m]=(y.G0,y[m])
        for a in ('cal_','point_'):met[a+m]=(y.G0,y[a+m])
    b=metrics(y,met)
    out=table(b,['panel','method']);out.to_csv(D/'performance.csv',index=False)
    t=b.query("panel=='primary'").copy()
    for k in ['n','f','a','q','switch']:
        table(t,[k,'method']).to_csv(D/('by_'+k+'.csv'),index=False)
    print(out.round(6).to_string(index=False))
    a=y.query('n<=12')
    print('positive graphs',sum(a.groupby('s').flip.sum()>0),'peak switches',a.switch.sum(), 'flips by switch',a.groupby('switch').flip.sum().to_dict())
    print('by family')
    print(table(t.query("method in ['reuse','local','cal_local','match','cal_match']"),['f','method']).round(5).to_string(index=False))
    raw=t.query("method=='local'").groupby(['n','f','s'])
    cal=t.query("method=='cal_local'").groupby(['n','f','s'])
    ref=t.query("method=='reuse'").groupby(['n','f','s'])
    fields=['tp','fp','fn']
    A=raw[fields].sum().add_prefix('raw_').join(cal[fields].sum()).join((ref.abserr.mean()-cal.abserr.mean()).rename('gain')).reset_index()
    A.to_csv(D/'clean_graph.csv',index=False)
    x=a.local0-a.G0;w=a.local-a.G
    print('bias corr, RMS raw/cal, geometric delta sd',np.corrcoef(x,w)[0,1],np.sqrt((w*w).mean()),np.sqrt(((w-x)**2).mean()),(a.G-a.G0).std())
def bootstrap(A,func,seed):
    A=A.reset_index(drop=True)
    r=np.random.default_rng(seed)
    j=np.hstack([r.choice(g.index,(20000,len(g))) for _,g in A.groupby(['n','f'])])
    v=func(A,np.arange(len(A))[None,:]);u=func(A,j)
    return [[x[0],*np.quantile(y,[.05/8,1-.05/8])] for x,y in zip(v,u)]
def mainfunc(A,j):
    def f1(pre):
        tp,fp,fn=[A[pre+k].values[j].sum(1) for k in ('tp','fp','fn')]
        return 2*tp/np.maximum(2*tp+fp+fn,1.)
    return f1('')-f1('raw_'),A.gain.values[j].mean(1)
def cleanboot():
    v=bootstrap(pd.read_csv(D/'clean_graph.csv'),mainfunc,9122901);print('H1 H2',v)
    return v
if __name__=='__main__':
    if sys.argv[1]=='predict':prefix()
    else:clean();cleanboot()
