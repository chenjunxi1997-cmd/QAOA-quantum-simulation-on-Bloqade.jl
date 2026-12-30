from pathlib import Path
import numpy as np, csv, hashlib
from scipy.optimize import minimize
from itertools import combinations
K6=2*np.pi*862690/4
D=Path('data')
def save(file,rows):
    with (D/(file+'.csv')).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def lock(name,files):
    Path(name+'.sha256').write_text(''.join(hashlib.sha256(Path(p).read_bytes()).hexdigest()+'  '+str(p)+'\n' for p in files))
def verify(name):
    for line in Path(name+'.sha256').read_text().splitlines():
        h,f=line.split();assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
def rng(s,role,k=0):return np.random.default_rng([14,20261230,int(s),role,k])
def cubic(n,r):
    for u in range(100000):
        z=r.permutation(np.repeat(np.arange(n),3)).reshape(-1,2)
        e=set(tuple(sorted(x)) for x in z)
        if len(e)!=len(z) or any(i==j for i,j in e):continue
        color={0:1}
        for _ in range(n):
            for i,j in sorted(e):
                if i in color and j not in color:color[j]=-color[i]
                if j in color and i not in color:color[i]=-color[j]
        if len(color)==n and any(color[i]==color[j] for i,j in e):return sorted(e)
    raise RuntimeError('cubic rejection')
def make(n,f,s):
    r=rng(s,0);h=n//2
    if f==1:
        free=[0];e=[]
        for i in range(1,n-1,2):
            j=free.pop(r.integers(len(free))); e.extend([(i,j),(i,i+1),(j,i+1)]);free.extend([i,i+1])
        e.append((r.choice(free),n-1))
    elif f==2:
        e=[(i,i+h) for i in range(h)]+[(i,i+1) for i in range(n-1) if i!=h-1]
        e.extend([(i,i+h+1) if r.integers(2) else (i+1,i+h) for i in r.permutation(h-1)[:2]])
    elif f==3:
        e=[(i,(i+1)%n) for i in range(n)]
        skip=np.ones(n-6,dtype=int);skip[r.permutation(n-6)[:3]]=3
        start=r.integers(n)
        for t in skip:
            if t==3:e.append((start,(start+2)%n))
            start=(start+t)%n
    elif f==4:
        e=[(0,1)];deg=np.zeros(n);deg[:2]=1
        for v in range(2,n):
            pool=[(i,j) for i,j in e if max(deg[i],deg[j])<5]
            if not pool:return None,None,-1
            i,j=pool[r.integers(len(pool))]
            e.extend([(i,v),(j,v)]);deg[[i,j]]+=1;deg[v]=2
    elif f==5:e=cubic(n,r)
    else:
        while True:
            code=r.integers(0,n,n-2).tolist()
            deg=1+np.bincount(code,minlength=n)
            e=set()
            for v in code:
                i=int(np.flatnonzero(deg==1)[0])
                e.add(tuple(sorted((i,v))))
                deg[i]-=1;deg[v]-=1
            e.add(tuple(np.flatnonzero(deg==1)))
            avail=sorted(set(combinations(range(n),2))-e)
            e=sorted(e|{avail[k] for k in r.choice(len(avail),n//2,replace=False)})
            if np.bincount(np.array(e).ravel(),minlength=n).max()>5:continue
            color={0:1}
            for _ in range(n):
                for i,j in e:
                    if i in color and j not in color:color[j]=-color[i]
                    if j in color and i not in color:color[i]=-color[j]
            if any(color[i]==color[j] for i,j in e):break
    w=rng(s,1).uniform(.3,1.2,len(e)) if f==6 else rng(s,1).uniform(.5,1,len(e));w*=.75/w.mean()
    W=np.zeros((n,n))
    for (i,j),v in zip(e,w):W[i,j]=W[j,i]=v
    A=(W>0).astype(float)
    assert (f>=5 or np.trace(A@A@A)>0) and np.linalg.matrix_power(np.eye(n)+A,n).min()>0 and np.isclose(W.sum(),1.5*len(e))
    i,j=np.triu_indices(n,1)
    k=3*K6*(W[i,j]/K6)**(4/3)
    x0=(rng(s,2).random((n,3))-.5)*((K6/w)**(1/6)).mean()*(n/.7405)**(1/3)
    def energy(x):
        d=x.reshape(n,3)[i]-x.reshape(n,3)[j]
        q=(d*d).sum(axis=1)+1e-6
        g=(2*(k-3*K6/q**4))[:,None]*d
        grad=np.zeros((n,3));np.add.at(grad,i,g);np.add.at(grad,j,-g)
        return np.sum(K6/q**3+k*q),grad.ravel()
    res=minimize(energy,x0.ravel(),method='L-BFGS-B',jac=True,options={'maxiter':20*n*n,'ftol':1e-12,'gtol':1e-8})
    return W,res.x.reshape(n,3),res.nit
def coupling(x):
    d=np.linalg.norm(x[:,None]-x[None,:],axis=2)
    np.fill_diagonal(d,np.inf)
    return K6/d**6
def draw(task):
    panel,n,f,m=task;batch=[];tries=[]
    for z in range(10000):
        s=140000000+n*100000+10000*f+z
        W,x,it=make(n,f,s)
        sep=None
        if it!=-1:
            J=coupling(x);sep=J[W>0].min()-J[W==0].max()
        valid=it!=-1 and sep>0
        tries.append(dict(panel=panel,s=s,n=n,f=f,it=it,sep=sep,keep=int(valid)))
        if valid:batch.append((panel,s,n,f,W,x))
        if len(batch)==m:break
    assert len(batch)==m
    print(panel,n,f,len(tries),flush=True)
    return tries,batch
if __name__=='__main__':
    from multiprocessing import Pool
    import sys
    verify('PLAN')
    D.mkdir(exist_ok=True)
    tasks=[('M',n,f,3) for n in (10,12) for f in range(1,6)]+[('L',n,5,1) for n in [16,18,20]]
    graphs=[];sites=[];edges=[];attempts=[]
    with Pool(5) as pool:
        for t,b in pool.map(draw,tasks):
            attempts.extend(t)
            for rep,(panel,s,n,f,W,x) in enumerate(b):
                J=coupling(x);dx=.08*rng(s,3).normal(size=(n,3))
                det=.05*rng(s,4).normal(size=n)
                amp=.01*rng(s,5).normal()
                for i,(a,bb,c) in enumerate(x):
                    sites.append(dict(s=s,i=i,x=a,y=bb,z=c,dx=dx[i,0],dy=dx[i,1],dz=dx[i,2],det=det[i]))
                graphs.append(dict(panel=panel,s=s,n=n,f=f,rep=rep,amp=amp))
                for i,j in combinations(range(n),2):edges.append(dict(s=s,i=i,j=j,w=W[i,j],J=J[i,j]))
    assert len(set(q['s'] for q in graphs))==33
    keys=['graphs','sites','edges','attempts']
    for k in keys:save(k,locals()[k])
    lock('input',[D/(k+'.csv') for k in keys])
