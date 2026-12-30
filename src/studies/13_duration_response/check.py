import hashlib
from predict import *
from math import factorial
from pathlib import Path
for t in ['PLAN','input','theory','prediction','refcode','reference']:verify(t)
past=set(pd.read_csv('previous.csv').digest);assert len(past)==104
g=read('graphs')
e=read('edges')
x=read('sites')
v=read('attempts')
assert (set(g.s)==set(v.query('keep==1').s)) and len(g)==120 and v.keep.sum()==120
seen=set()
for a in g.itertuples():
    h=e[e.s==a.s].sort_values(['i','j'])
    xy=x[x.s==a.s].sort_values('i')[['x','y','z']].values
    dist=np.linalg.norm(xy[h.i]-xy[h.j],axis=1);assert abs(h.J-2*np.pi*862690/4/dist**6).max()<2e-12
    assert h.J[h.w>0].min()>h.J[h.w==0].max()
    assert abs(h.w[h.w>0].mean()-.75)<1e-14
    A=np.zeros((a.n,a.n))
    A[h.i,h.j]=(h.w>0).values
    A+=A.T
    assert (np.linalg.matrix_power(np.eye(a.n)+A,a.n)>0).all()
    assert any(np.trace(np.linalg.matrix_power(A,k))>0 for k in range(3,a.n+1,2))
    if a.f==5:assert (A.sum(0)==3).all()
    if a.f==6:assert A.sum(0).max()<=5 and A.sum()==34
    sig=hashlib.sha256(h.w.to_numpy(dtype='<f8').tobytes()).hexdigest()
    assert sig not in past|seen
    seen.add(sig)
print('target vectors unique and distinct from 104 pilot controls',len(seen))
w=read('response').query('center==.5').sort_values(['s','a','q','k'])
z=read('ref').sort_values(['s','a','q','k','u'])
assert np.all(z.iloc[::9][keys].values==w[keys].values)
def gap(x):return x[:,:,:,:4].max(3)-x[:,:,:,4:].max(3)
a=z.truth.values.reshape(-1,2,2,8,9)
b=gap(a)
sw=(b[:,:,0]>=0)!=(b[:,:,1]>=0)
for k in (8,4,2,1):print('grid points, changes',8//k+1,np.count_nonzero(np.diff(sw[...,::k],axis=-1)))
rows=[]
for n in [4,7]:
 # For the Chebyshev roots, product of distances on [0,1] <= 2^(1-2n).
 eps=.5*(w.width.values/3)**n*2**(1-2*n)/factorial(n)
 pred=z['cheb%d'%n].values.reshape(-1,9)
 assert np.all(abs(pred-a.reshape(-1,9))<=eps[:,None]+1.e-10)
 for name in ['M','L','X']:
    idx=(w.panel==name).values
    rows.append([name,n,np.median(eps[idx]),eps[idx].max()])
print('Chebyshev derivative bound medians, maxima',rows)
pd.DataFrame(rows,columns=['panel','nodes','median','maximum']).to_csv('summary/interpolation_bounds.csv',index=False)
u=np.arange(9)/8-.5
d=w[['c'+str(i) for i in range(9)]].values@np.vander(u,9,increasing=True).T
print('midpoint 8 worst error on entire grid',np.max(abs(d-a.reshape(-1,9))))
print('OK')
