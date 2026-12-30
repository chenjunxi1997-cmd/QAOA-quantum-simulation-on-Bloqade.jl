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
if __name__=='__main__':
    verify('plan');verify('input')
    data=[]
    for r in read('graphs'):
        s,n,f=map(int,r.values())
        x=np.array([[float(z[k]) for k in 'xyz'] for z in read('sites') if int(z['s'])==s])
        J=coupling(x);W=np.zeros_like(J)
        for e in read('edges'):
            if int(e['s'])!=s:continue
            i,j=int(e['i']),int(e['j'])
            W[i,j]=W[j,i]=float(e['w'])
        W*=2/W.sum()
        tags=list(product([3,5],[0.,1.],[0,4],range(1,9)))
        h=np.array([params(s,p,k/4,a,q) for p,a,q,k in tags])
        z=Bank(J,W).score(h,0)[:,0]
        for (p,a,q,k),v in zip(tags,z):data.append(dict(s=s,n=n,f=f,p=p,a=a,q=q,k=k,Q=v))
        print(s,len(data),flush=True)
    save('scores',data);lock('truth',[D/'scores.csv'])
