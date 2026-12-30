"""Numerical and design audits of the clock panel."""
from audit import *
r=pd.read_csv('derived/main/clock.csv').query('j==4')
g=pd.read_csv('derived/main/grid.csv')
for p,l in g.groupby('p'):
 v=l.pivot(index='s',columns=['a','q'],values='peak')
 print('Improved grid peak, p=',p,(v[1,0]>v[0,0]).sum(),(v[1,4]>v[0,4]).sum())
print(g.assign(loss=(-g.g).clip(lower=0)).groupby(['p','a','q']).loss.agg(['mean','max']))
print('fixed-index positive',r.groupby('p').agg(fixed0=('fixed0',lambda x:sum(x>0)),fixed1=('fixed1',lambda x:sum(x>0))))
from collections import defaultdict
for z in [8,9]:
 l=defaultdict(list)
 for s in read(z,'graphs').s:
    for m in ([0,1,6,7,8] if z==8 else [0,1,2,6,7]):l[s+m*(1000 if z==8 else 1000000)].append((s,m))
 print('duplicate scalar keys',z,sum(len(v)>1 for v in l.values()))
 if z==8:print([q for q in l.values() if len(q)>1][:4])
# Verify the rerun in a separate implementation in the lab basis
from scipy.sparse import diags,csr_matrix
from scipy.sparse.linalg import expm_multiply
sco=pd.read_csv('replication/data/scores.csv')
sites=pd.read_csv('replication/data/sites.csv')
edges=pd.read_csv('replication/data/edges.csv')
pul=pd.read_csv('replication/data/pulses.csv')
errs=[]
for s,w in sco[sco.n<=12].groupby('s'):
    e=edges.query('s==@s');i=e.i.values;j=e.j.values
    x=sites.query('s==@s')[['x','y','z']].to_numpy()
    J=2*np.pi*862690/4/np.linalg.norm(x[i]-x[j],axis=1)**6
    n=len(x);k=np.arange(1<<n);b=((k[:,None]>>np.arange(n))&1)
    c=(b[:,i]^b[:,j])@e.w.values/e.w.sum()
    h=(4*b[:,i]*b[:,j]-2*(b[:,i]+b[:,j]))@J
    X=csr_matrix((len(k),len(k)),dtype=complex)
    for t in range(n):
        low=k[b[:,t]==0];X+=csr_matrix((np.ones(len(low)),(low+(1<<t),low)),shape=X.shape)
    def step(v,time,z):return expm_multiply((-1j*time)*(diags(h)+z*X+z.conjugate()*X.T),v)
    init=np.zeros(len(k),complex);init[0]=1.;init=step(init,.1,2.5j*np.pi)
    for p,a,q,l in [(3,0,4,1),(3,1,0,5),(5,0,0,8),(5,1,4,2)]:
        v=init.copy()
        for u in pul.query('s==@s and p==@p').itertuples():
            T={1:l/4,2:.25+a*(2-l/4)}.get(u.layer,u.gamma)
            v=step(v*np.exp(-1j*T*h),u.beta,7.85*(-1 if u.layer>1 and q else 1))
        errs.append(abs(abs(v)**2@c-w.query('p==@p and a==@a and q==@q and k==@l').Q.iloc[0]))
print('independent occupation-basis checks',len(errs),max(errs))
assert max(errs)<1e-10
x=pd.read_csv('derived/main/scores.csv')
z=[]
for (s,p,a),l in x.groupby(['s','p','a']):
 v=l.sort_values(['q','k']).Q.to_numpy().reshape(2,8)
 G=v[:,:4].max(1)-v[:,4:].max(1)
 d=abs(G[0]-G[1])/2;u=G.mean()
 z.append(dict(s=s,p=p,a=a,bias=u,absmean=abs(u),response=d,abs_signal=np.mean(abs(v[0]-v[1]))/2,margin=abs(u)-d,flip=int(G[0]*G[1]<0)))
z=pd.DataFrame(z);assert (z.flip==(z.margin<0)).all()
print(z.groupby(['p','a']).mean().to_string())
z.to_csv(out/'envelopes.csv',index=False)

# Descriptive classification differences with the same exact reference.
a=read(9,'evaluated').query("panel=='primary'").copy()
assert np.all(a.flip == (a.G * a.G0 < 0))
print(a.groupby(['switch','flip']).size())
for m in ('cal_local','point_local'):
    a[m+'_error']=((a[m] * a.G0 < 0) != a.flip).astype(int)
h=a.groupby(['f','n','s']).agg(events=('flip','sum'),gap=('cal_local_error','sum'),point=('point_local_error','sum')).reset_index()
r=np.random.default_rng(103145)
I=np.hstack([r.choice(g.index,(20000,len(g))) for _,g in h.groupby(['f','n'])])
for m in ('gap','point'):
    x=h.events.values-h[m].values
    print(m,'net errors prevented vs reuse /1920, descriptive stratified interval',x.sum(),np.quantile(x[I].sum(1),[.025,.975]))
print('Maximum static target loss', (pd.read_csv('derived/main/layout.csv').eval('target-encoded')).max())

