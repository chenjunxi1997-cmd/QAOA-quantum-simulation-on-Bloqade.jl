from run import verify,D,save,read
import sys
import pandas as pd
import numpy as np
from itertools import product,combinations
for key in ['INPUT','PLAN','PREDICT','TRUTH']: verify(key)
index=['s','n','f','sigma','p','alpha','q']
keys=index+['k']
df=pd.read_csv(D/'truth.csv').merge(pd.read_csv(D/'proxies.csv'),on=keys,validate='one_to_one')
assert len(df)==5120 and np.isfinite(df).all().all()
df=df.sort_values(keys)
models=['c6','c8','mid','match']
cols=['Q']+models
def gap(v):return max(v[:4])-max(v[4:])
def best(v):return np.argsort(-v,kind='stable')[:2]
def rad(v,a):
    # theta=arcsin sqrt(Q). All losing points must stay below one winning witness.
    theta=np.arcsin(np.sqrt(v))
    I,J=(range(4),range(4,8)) if gap(v)>=0 else (range(4,8),range(4))
    return max(0.,max(min((theta[i]-theta[j])/max(a[i]+a[j],1e-14) for j in J) for i in I))
rows=[]
for tags,h in df.groupby(index):
    d=dict(zip(index,tags));assert list(h.k)==list(range(1,9))
    v=h.Q.to_numpy();ix=int(np.argmax(v))
    d.update(grid=v[ix],opt=ix+1,A=max(v[:2]),pair=max(v[[0,6]]),random2=np.mean([max(v[i],v[j]) for i,j in combinations(range(8),2)]),G=gap(v))
    d['r_a']=rad(v,(2-h.k.to_numpy()/4)*h.stdD.to_numpy())
    d['r_phi']=rad(v,h.stdN.to_numpy())
    d['r_J']=rad(v,1.17+h.k.to_numpy()/4+d['alpha']*(2-h.k.to_numpy()/4))
    for model in models:
        y=h[model].to_numpy()
        candidates=best(y)
        j=sorted(candidates,key=lambda i:(-v[i],i))[0]
        d[model]=v[j];d[model+'_pick']=j+1
        d[model+'_G']=gap(y);d[model+'_sign']=int((gap(y)>=0)==(gap(v)>=0))
        d[model+'_mae']=abs(v-y).mean();d[model+'_one']=v[candidates[0]]
        d[model+'_time']=1.17+(j+1)/4+d['alpha']*(2-(j+1)/4)
    rows.append(d)
U=pd.DataFrame(rows);U.to_csv(D/'choices.csv',index=False)
assert len(U)==640
S=U.query('sigma==0 and q in [0,4] and alpha in [0,1]').copy()
assert len(S)==224
P=[]
for (s,n,f,p,a),z in S.groupby(['s','n','f','p','alpha']):
    assert list(z.q)==[0,4]
    r=dict(s=s,n=n,f=f,p=p,alpha=a,delta=z.G.iloc[0]-z.G.iloc[1])
    for m in ['']+models:
        v=z[m+'_G' if m else 'G'].to_numpy()
        r[m+'flip']=int((v[0]>=0)!=(v[1]>=0))
        if m:r[m+'acc']=int(r[m+'flip']==r['flip'])
    P.append(r)
P=pd.DataFrame(P);P.to_csv(D/'pairs.csv',index=False)
G=S.groupby(['s','n','f'])[['c8','mid','A','c6','match','grid','pair','random2']].mean().join(P.groupby(['s','n','f'])[['flip','c8acc']].mean()).reset_index()
G.to_csv(D/'pergraph.csv',index=False)
assert len(G)==28
rng=np.random.default_rng(812229)
idx=np.hstack([rng.choice(g.index,size=(20000,len(g))) for _,g in G.groupby(['n','f'])])
def estimate(idx):
    def av(k):return G[k].to_numpy()[idx].mean(axis=-1)
    return [av('c8acc')-np.maximum(av('flip'),1-av('flip')),av('c8')-av('mid'),av('c8')-av('A')]
out=[]
for k,(x,y) in enumerate(zip(estimate(np.arange(28)),estimate(idx))):
    lo,hi=np.quantile(y,[.05/6,1-.05/6])
    floor=[0,-.002,0][k]
    out.append(dict(h=k+1,mean=x,lo=lo,hi=hi,threshold=floor,stat_pass=int(lo>floor)))
save('tests',out)
print(pd.DataFrame(out).round(7).to_string(index=False))
print('flips',P.flip.sum(),'of',len(P))
for m in models:
    a=P[m+'acc'].sum()
    print(m,'correct / true+ / false+ / sign / mae / firstQ',a,sum(P.flip*P[m+'flip']),sum((1-P.flip)*P[m+'flip']),sum(S[m+'_sign']),round(S[m+'_mae'].mean(),7),round(S[m+'_one'].mean(),7))
for m in models+['A','pair','random2','grid']:
    print(m,'Q loss hits',round(S[m].mean(),7),round((S.grid-S[m]).mean(),7),'N/A' if m=='random2' else sum(S.grid-S[m]<1e-10))
print('depth and time')
print(S.groupby(['p','alpha'])[['c8','c6','mid','match','grid','A','pair']].mean().round(6))
print('by n',S.groupby('n')[['grid','c6','c8','mid','A']].mean().round(6))
print('by f',S.groupby('f')[['grid','c6','c8','mid','A']].mean().round(6))
print('alpha contrast',P.groupby(['p','alpha']).delta.mean())
h=P.pivot(index=['s','n','f'],columns=['p','alpha'],values='delta')
contrast=((h[3,1]-h[3,0])+(h[5,1]-h[5,0]))/2
print('F1',contrast.mean(),sum(contrast>0),'of',len(contrast))
print('radii nominal',S[['r_a','r_phi','r_J']].median())
for k in [.001,.005,.01,.05]:
    print('certify',k,*(sum(S[key]>k) for key in ['r_a','r_phi','r_J']))
print('Q time',S.groupby('alpha')[['c8_time','mid_time','match_time']].mean())
# Boundary events: only sampled cell edges, not a count of all roots.
slices=U.query('n<=12 and p==5')
E=pd.read_csv(D/'edges.csv')
sites=pd.read_csv(D/'sites.csv')
bounds=[]
for s,z in slices.groupby('s'):
    x=sites[sites.s==s]
    x0=x[['x','y','z']].to_numpy(); dx=x[['ux','uy','uz']].to_numpy()
    from design import coupling
    e=np.sum(abs(coupling(x0)-coupling(x0+.08*dx)))/2
    for axis,others,key,dist in [('alpha',['q','sigma'],'r_a',.5),('q',['alpha','sigma'],'r_phi',np.pi/4),('sigma',['q','alpha'],'r_J',e)]:
        for _,h in z.groupby(others):
            a=h.sort_values(axis).to_dict('records')
            for r,t in zip(a,a[1:]):
                cross=int((r['G']>=0)!=(t['G']>=0))
                cert=max(r[key],t[key])>dist
                assert not(cert and cross)
                d={k:r[k] for k in index}
                d.update(axis=axis,end=t[axis],distance=dist,G0=r['G'],G1=t['G'],cross=cross,certified=int(cert))
                for m in models:
                    d[m]=int((r[m+'_G']>=0)!=(t[m+'_G']>=0))
                bounds.append(d)
B=pd.DataFrame(bounds);B.to_csv(D/'brackets.csv',index=False)
for a,z in B.groupby('axis'):
    print(a,len(z),'cross cert',sum(z.cross),sum(z.certified))
    for m in models:
        print(m,'TP FP FN',sum(z.cross*z[m]),sum((1-z.cross)*z[m]),sum(z.cross*(1-z[m])))
heat=slices.groupby(['sigma','alpha','q'])[['G','c8_G','mid_G']].mean().reset_index()
heat.to_csv(D/'map.csv',index=False)
print('heat',heat.query('sigma==0').round(5).to_string(index=False))
if (D/'timings.csv').exists():
    verify('TIME')
    T=pd.read_csv(D/'timings.csv')
    assert len(T)==168
    for r in T.itertuples():
        v=S[(S.s==r.s)&(S.p==5)&(S.q==4)&(S.alpha==1)][r.method].item()
        assert abs(v-r.Q)<1e-10
    med=T.pivot_table(index='n',columns='method',values='total',aggfunc='median')
    med.to_csv(D/'median.csv')
    print('wall seconds',med.round(5))
    print('clusters',T.groupby(['n','method']).blocks.mean().unstack())
