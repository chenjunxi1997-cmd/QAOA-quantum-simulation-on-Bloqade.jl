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
def setup(s,sig):
    raw=[t for t in read('sites') if int(t['s'])==s]
    x=np.array([[float(r[j])+sig*float(r['u'+j]) for j in 'xyz'] for r in raw])
    J=coupling(x);W=np.zeros_like(J)
    for r in read('edges'):
        if int(r['s'])!=s:continue
        i,j=int(r['i']),int(r['j'])
        if not sig:assert abs(J[i,j]-float(r['J']))<1e-10
        W[i,j]=W[j,i]=float(r['w'])
    W*=2/W.sum()
    return J,W,x
def situations(n,sig):
    grid=set(product((3,5),(0.,1.),(0,4))) if not sig else set()
    if n<=12:grid.update(product((5,),(0.,.5,1.),range(5)))
    return sorted(grid)
def run(exact):
    verify('PLAN');verify('INPUT')
    if exact:verify('PREDICT')
    records=[];t0=time.time()
    for r in read('graphs'):
        s,n,f=map(int,(r['s'],r['n'],r['f']))
        for sig in ([0.,.08] if n<=12 else [0.]):
            J,W,_=setup(s,sig);full=Bank(J,W)
            tags=[(p,a,q,k) for p,a,q in situations(n,sig) for k in range(1,9)]
            h=np.array([params(s,p,k/4,a,q) for p,a,q,k in tags])
            if exact:
                V=full.score(h,0)
                data={'Q':V[:,0],'stdD':V[:,1],'stdN':V[:,2]}
            else:
                data={'mid':full.score(h,1)[:,0],'match':full.score(h,2)[:,0]}
                for size in (6,8):
                    probe=Bank(J,W,size)
                    data['c'+str(size)]=probe.score(h,2)[:,0]
            for i,(p,a,q,k) in enumerate(tags):
                records.append(dict(s=s,n=n,f=f,sigma=sig,p=p,alpha=a,q=q,k=k,**{key:x[i] for key,x in data.items()}))
        print(s,len(records),round(time.time()-t0,2),flush=True)
    name='truth' if exact else 'proxies'
    assert len(records)==5120
    save(name,records)
    lock('TRUTH' if exact else 'PREDICT',[D/(name+'.csv')])
if __name__=='__main__':run(sys.argv[1]=='exact')
