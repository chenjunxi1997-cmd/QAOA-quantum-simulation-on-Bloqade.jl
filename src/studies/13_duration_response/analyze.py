from predict import *
from math import factorial
from pathlib import Path
out=Path('summary');out.mkdir(exist_ok=True)
def write(v,name):
    v.to_csv(out/(name+'.csv'),index=False)
for t in ['PLAN','input','theory','prediction','refcode','reference']:verify(t)
g=read('graphs').sort_values('s').reset_index(drop=True);G=len(g)
assert G==120
z=read('ref').sort_values(['s','a','q','k','u'])
c=read('response').sort_values(['s','a','q','k','center'])
assert not z.duplicated(keys+['u']).any() and not c.duplicated(keys+['center']).any()
U=np.arange(9)/8; assert np.all(z.u.values.reshape(-1,9)==U)
def mat(x):return np.array(x).reshape(G,2,2,8,9)
def grid(x):return np.array(x).reshape(G,2,2,8)
assert np.all(mat(z.s)==g.s.values[:,None,None,None,None])
Y=mat(z.truth)
print('coefficient normalization max discrepancy',c.norm_err.max())
pred={k:mat(z[k]) for k in ['kick','cheb4','cheb7']}
errlist=[];bounds={};bs=[];max_viol=-1
def max_violation(err,bound):
    v=(err-bound).max()
    assert v<1e-10,v
    return v
for x0,name in [(0.,'E'),(.5,'M')]:
    w=c[c.center==x0]
    assert np.all(w[keys].values==z[z.u==0][keys].values)
    xx=U-x0
    S=np.zeros_like(Y)
    for p in range(9):
        S+=grid(w['c'+str(p)])[...,None]*xx**p
        model=name+str(p)
        pred[model]=S.copy()
        assert abs(S[...,int(x0*8)]-Y[...,int(x0*8)]).max()<2e-11
        if p not in [4,8]:continue
        def v(key):return grid(w['p%d_'%p+key])
        # Uniform analytic and state bounds for r=|u-u0|.
        r=abs(xx)
        spectral=.5*(grid(w.width)[...,None]*r/3)**(p+1)/factorial(p+1)
        E=v('state')[...,None]*r**(p+1)
        poly_tail=sum(abs(v('h'+str(i)))[...,None]*r**i for i in range(p+1,2*p+1))
        unif=E*(1+.5*E)+poly_tail
        # Endpoint, u=1, assessed without using truth.
        R=v('d1')+v('d2')+v('d3')
        mu=v('mu')
        defect=abs(mu-S[...,8])+2*R*v('sigma')+R**2*np.maximum(mu,1-mu)
        raw=np.minimum(defect,spectral[...,8])
        bounds[model]=raw+1e-10
        err=abs(S-Y)
        max_viol=max(max_viol,max_violation(err,spectral),max_violation(err,unif),max_violation(err[...,8],defect))
        corr=z[z.u==1][keys].reset_index(drop=True)
        for label,vv in [('pred',S[...,8]),('truth',Y[...,8]),('err',err[...,8]),('spectral',spectral[...,8]),('uniform',unif[...,8]),('defect',defect),('bound',raw),('state_defect',R)]:
            corr[label]=vv.ravel()
        corr['model']=model;bs.append(corr)
print('max violation incl centers',max_viol)
bs=pd.concat(bs)
write(bs,'candidates')
md=[]
for (panel,model),d in bs.groupby(['panel','model']):
    md.append(dict(panel=panel,model=model,count=len(d),bound_median=d.bound.median(),defect_median=d.defect.median(),uniform_median=d.uniform.median(),spectral_median=d.spectral.median(),bound_worst=d.bound.max(),uniform_worst=d.uniform.max(),spectral_worst=d.spectral.max(),bound_q95=d.bound.quantile(.95),below_002=(d.bound<=.002).mean(),uniform_below_002=(d.uniform<=.002).mean(),all_uniform=np.max(d.uniform),errmax=d.err.max(),fails=(d.err>d.bound+1e-10).sum()))
md=pd.DataFrame(md);write(md,'bounds');print(md.round(8).to_string(index=False))
def gap(q):return q[:,:,:,:4].max(3)-q[:,:,:,4:].max(3)
def sw(h):return (h[:,:,0]>=0)!=(h[:,:,1]>=0)
def B(h):return h[:,1,0]-h[:,1,1]-h[:,0,0]+h[:,0,1]
def means(a):return a.reshape(G,-1).mean(1)
def sums(a):return a.reshape(G,-1).sum(1)
true=Y[...,8];gt=gap(true);g0=gap(Y[...,0]);Bt=B(gt);B0=B(g0)
base=g.copy()
base['B3']=B0;base['B5']=Bt;base['diff']=B0-Bt
for j in (0,1):
    base['s3_'+str(j)]=sw(g0)[:,j]
    base['s5_'+str(j)]=sw(gt)[:,j]
write(base,'exact')
print('exact',base.groupby('panel').agg(d=('diff','mean'),pos=('diff',lambda x:(x>0).sum()),sw30=('s3_0','sum'),sw31=('s3_1','sum'),sw50=('s5_0','sum'),sw51=('s5_1','sum')).to_string())
rows=[];decision=[];sweeps=[];dense=[];cells=[]
def sgrid(ix):return (np.abs(U-ix)>1.e-10)
for model,H in pred.items():
    p=H[...,8];h=gap(p);dev=abs(p-true)
    l=true.max(3)-np.take_along_axis(true,p.argmax(3)[...,None],3)[...,0]
    y=g.copy();y['model']=model
    y['mae']=means(dev);y['worst']=dev.reshape(G,-1).max(1)
    y['B_mae']=abs(B(h)-Bt);y['gapmae']=means(abs(h-gt))
    y['sign_errors']=sums((h>=0)!=(gt>=0));y['switch_errors']=sums(sw(h)!=sw(gt))
    y['TP']=sums(sw(h)&sw(gt));y['FP']=sums(sw(h)&~sw(gt));y['FN']=sums(~sw(h)&sw(gt))
    y['correct_top']=sums(p.argmax(3)==true.argmax(3));y['regret']=means(l)
    y['other_mae']=means(abs(H-Y)[...,sgrid(0)&sgrid(.5)])
    rows.append(y)
    for tag in ['M','L','X']:
        b=(g.panel==tag).values
        for j,t in enumerate(U):
            q=abs(H[b,...,j]-Y[b,...,j]);sweeps.append(dict(panel=tag,model=model,u=t,mae=q.mean(),worst=q.max()))
    if model not in bounds:continue
    ep=bounds[model]
    low=np.maximum(0.,p-ep);high=np.minimum(1.,p+ep)
    assert np.all(low<=true) and np.all(true<=high)
    gl=low[:,:,:,:4].max(3)-high[:,:,:,4:].max(3)
    gu=high[:,:,:,:4].max(3)-low[:,:,:,4:].max(3)
    assert np.all(gl<=gt) and np.all(gt<=gu)
    sure=(gl>=0)|(gu<0);ss=sure.all(2)
    assert not np.any(sure&((h>=0)!=(gt>=0))) and not np.any(ss&(sw(h)!=sw(gt)))
    best=np.arange(8)==p.argmax(3)[...,None]
    win=(low*best).sum(3)>np.where(best,-np.inf,high).max(3)
    assert not np.any(win&(p.argmax(3)!=true.argmax(3)))
    bl=gl[:,1,0]-gu[:,1,1]-gu[:,0,0]+gl[:,0,1]
    bu=gu[:,1,0]-gl[:,1,1]-gl[:,0,0]+gu[:,0,1]
    assert np.all(bl<=Bt) and np.all(Bt<=bu)
    yr=g.copy();yr['model']=model;yr['sector']=sums(sure);yr['switch']=sums(ss)
    yr['index']=sums(win);yr['Bdiffpos']=B0>bu;yr['Bdiffneg']=B0<bl
    yr['B_lo']=bl;yr['B_hi']=bu;yr['B_width']=bu-bl
    decision.append(yr)
    for i,cl,q in np.ndindex(G,2,2):
        cells.append([model,g.panel[i],g.s[i],cl,q,h[i,cl,q],gt[i,cl,q],gl[i,cl,q],gu[i,cl,q],sure[i,cl,q],win[i,cl,q]])
write(pd.DataFrame(cells,columns='model panel s a q gh gt gl gu sector_cert peak_cert'.split()),'intervals')
swp=pd.DataFrame(sweeps);write(swp,'sweep')
dec=pd.concat(decision);write(dec,'decisions')
coverage=dec.groupby(['panel','model']).agg(graphs=('s','size'),sectors=('sector','sum'),switches=('switch','sum'),index=('index','sum'),Bpos=('Bdiffpos','sum'),Bneg=('Bdiffneg','sum'),Bwidth=('B_width','mean')).reset_index()
write(coverage,'coverage');print(coverage.to_string(index=False))
df=pd.concat(rows);write(df,'by_graph')
def agg(fields):
    return df.groupby(fields).agg(graphs=('s','size'),mae=('mae','mean'),worst=('worst','max'),B_mae=('B_mae','mean'),gapmae=('gapmae','mean'),sector_errors=('sign_errors','sum'),switch_errors=('switch_errors','sum'),tp=('TP','sum'),fp=('FP','sum'),fn=('FN','sum'),top_hits=('correct_top','sum'),regret=('regret','mean'),other_mae=('other_mae','mean')).reset_index()
pm=agg(['panel','model']);write(pm,'metrics');write(agg(['panel','n','f','model']),'cells')
print(pm[pm.model.isin(['E4','M4','E8','M8','cheb4','cheb7','kick'])].round(9).to_string(index=False))
m=g[g.panel=='M'].reset_index(drop=True)
rng=np.random.default_rng(132606)
index=np.hstack([rng.choice(a.index,(20000,len(a))) for _,a in m.groupby(['n','f'])])
b=df.pivot(index='s',columns='model',values='mae').loc[m.s]
tests=[]
for j,y in enumerate([b.E4,b.E4-b.E8,b.E4-b.M4,b.kick-b.M8]):
    lo,hi=np.quantile(y.values[index].mean(1),[.00625,.99375])
    tests.append(dict(test='P'+str(j+1),estimate=y.mean(),lower=lo,upper=hi,positive=(y>0).sum(),passed=hi<.002 if j==0 else lo>0))
tests=pd.DataFrame(tests);write(tests,'tests');print(tests.to_string(index=False))
trials=read('attempts').groupby(['panel','n','f']).keep.agg(['size','sum']).reset_index();write(trials,'sampling')
print('OK')

