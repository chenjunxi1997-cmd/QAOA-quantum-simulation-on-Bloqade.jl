import os,sys,ctypes as ct,hashlib,time,csv
import numpy as np
from itertools import product
from design import D,save,coupling,schedule
def sha(x):
    return hashlib.sha256(open(x,'rb').read()).hexdigest()
def lock(name,files):
    with open(name+'.sha256','w') as f:
        for x in files:f.write(sha(x)+'  '+str(x)+'\n')
def verify(name):
    for line in open(name+'.sha256'):
        h,x=line.split();assert sha(x)==h,x
def read(k):
    with open(D/(k+'.csv')) as f:return list(csv.DictReader(f))
lib=ct.CDLL('./spin.so')
ptr=ct.c_void_p
lib.create.argtypes=[ct.c_int,ptr,ptr];lib.create.restype=ptr
lib.drop.argtypes=[ptr];lib.drop.restype=None
lib.batch.argtypes=[ptr,ct.c_int,ct.c_int,ptr,ptr];lib.batch.restype=None
class Bank:
    def __init__(self,J,W,size=None):
        n=len(J); sub={}
        for i,j in zip(*np.where(np.triu(W)>0)):
            if size:
                order=np.argsort(-(J[i]+J[j]),kind='stable')
                ids=tuple(sorted([i,j]+[a for a in order if a!=i and a!=j][:size-2]))
            else:ids=tuple(range(n))
            if ids not in sub:sub[ids]=np.zeros((len(ids),len(ids)))
            a,b=ids.index(i),ids.index(j)
            sub[ids][a,b]=sub[ids][b,a]=W[i,j]
        self.items=[]
        assert abs(sum(w.sum()/2 for w in sub.values())-1)<1e-10
        for ids,w in sub.items():
            A=np.ascontiguousarray(J[np.ix_(ids,ids)])
            self.items.append(lib.create(len(ids),A.ctypes.data,w.ctypes.data))
    def __del__(self):
        for v in self.items:lib.drop(v)
    def score(self,h,m):
        h=np.ascontiguousarray(h,dtype=float);assert h.shape[1]==12
        z=np.zeros((len(h),3));out=np.zeros_like(z)
        for obj in self.items:
            lib.batch(obj,len(h),m,h.ctypes.data,out.ctypes.data)
            z+=out
        assert np.all((z[:,0]>=0)&(z[:,0]<=1))
        return z
def params(s,p,x,a,q):
    gamma,beta=schedule(s,p,x,a)
    h=np.zeros(12);h[:2]=[p,q*np.pi/4];h[2:2+p]=gamma;h[7:7+p]=beta
    return h
from functools import lru_cache
@lru_cache(None)
def rows(name):return read(name)
def setup(s,d):
    raw=[t for t in rows('sites') if int(t['s'])==s and int(t['d'])==d]
    x=np.array([[float(r[j]) for j in 'xyz'] for r in raw]); off=np.array([float(r['offset']) for r in raw])
    J=coupling(x);W=np.zeros_like(J)
    for r in rows('edges'):
        if int(r['s'])!=s:continue
        i,j=int(r['i']),int(r['j'])
        if not d:assert abs(J[i,j]-float(r['J']))<1e-10
        W[i,j]=W[j,i]=float(r['w'])
    W*=2/W.sum()
    return J,W,off
def cases(n):
    if n<=12:return list(product([0.,.5,1.],range(5),range(1,9)))
    return list(product([0.],[0,3] if n==14 else [3],range(1,9)))
def simulate(stage):
    verify('PLAN');verify('INPUT')
    if stage!='proxy':verify('proxy')
    if stage=='shift':verify('anchor')
    data=[];times=[];t0=time.time()
    for g in rows('graphs'):
        s,n,f=map(int,g.values())
        tags=cases(n)
        h=np.array([params(s,5,k/4,a,q) for a,q,k in tags])
        for d in range(5 if n<=12 else 3):
            if (stage=='anchor' and d) or (stage=='shift' and not d):continue
            J,W,_=setup(s,d)
            res={}
            for name,m,k in ([('local',0,8),('match',2,None),('mid',1,None)] if stage=='proxy' else [('Q',0,None)]):
                t=time.perf_counter();model=Bank(J,W,k)
                u=time.perf_counter();res[name]=model.score(h,m)[:,0]
                v=time.perf_counter()
                times.append(dict(s=s,n=n,f=f,d=d,method=name,blocks=len(model.items),count=len(tags),setup=u-t,runtime=v-u))
                del model
            for i,(a,q,k) in enumerate(tags):
                data.append(dict(s=s,n=n,f=f,d=d,a=a,q=q,k=k,**{name:r[i] for name,r in res.items()}))
        print(stage,s,len(data),round(time.time()-t0,1),flush=True)
    save(stage,data);save('times_'+stage,times)
    lock(stage,[D/(stage+'.csv')])
if __name__=='__main__':simulate(sys.argv[1])
