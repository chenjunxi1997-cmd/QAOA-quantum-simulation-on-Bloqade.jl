from pathlib import Path
import numpy as np, csv
from scipy.optimize import minimize
from itertools import combinations
K6=2*np.pi*862690/4
D=Path('data')
def save(file,rows):
    with (D/(file+'.csv')).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def make(n,f,s):
    r=np.random.default_rng(s);h=n//2
    if f==1:
        e=[(i,(i+1)%n) for i in range(n)]
        perm=r.permutation(n-6)[:3]
        skip=np.ones(n-6,dtype=int);skip[perm]=3
        start=r.integers(n)
        for t in skip:
            if t==3:e.append((start,(start+2)%n))
            start=(start+t)%n
    else:
        e=[(0,1)]
        deg=np.zeros(n);deg[:2]=1
        for v in range(2,n):
            pool=[(i,j) for i,j in e if max(deg[i],deg[j])<5]
            if not pool:return None,None,-1
            i,j=pool[r.integers(len(pool))]
            e.extend([(i,v),(j,v)])
            deg[[i,j]]+=1;deg[v]=2
    w=np.random.default_rng(s+1000000).uniform(.5,1,len(e));w*=.75/w.mean()
    W=np.zeros((n,n))
    for (i,j),v in zip(e,w):W[i,j]=W[j,i]=v
    A=(W>0).astype(float)
    assert np.trace(A@A@A)>0 and np.linalg.matrix_power(np.eye(n)+A,n).min()>0 and np.isclose(W.sum(),1.5*len(e))
    i,j=np.triu_indices(n,1)
    k=3*K6*(W[i,j]/K6)**(4/3)
    x0=(np.random.default_rng(s+6000000).random((n,3))-.5)*((K6/w)**(1/6)).mean()*(n/.7405)**(1/3)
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
def schedule(s,p,x,alpha):
    r=np.random.default_rng(s+7000000)
    def prop(k):
        a=r.uniform(.8,1.2,k);return a/a.sum()
    b=np.r_[.15,.42*(np.array([.5,.5]) if p==3 else prop(4))]
    a=np.r_[x,.25+alpha*(2-x),.25*prop(p-2)]
    assert np.isclose(.1+sum(a)+sum(b),1.17+x+alpha*(2-x)) and min(a)>=.04 and max(b)<=.215
    return a,b
def generate():
    graphs=[];attempts=[];sites=[];edges=[];pulses=[]
    for n in (10,12,14,18):
        for f in (1,2):
            kept=0
            for z in range(900):
                s=9000000+10000*n+1000*f+z
                W,x,it=make(n,f,s)
                if it==-1:
                    attempts.append(dict(s=s,n=n,f=f,margin="",it=it));continue
                J=coupling(x)
                sep=J[W>0].min()-J[W==0].max()
                attempts.append(dict(s=s,n=n,f=f,margin=sep,it=it))
                if sep<=0:continue
                graphs.append(dict(s=s,n=n,f=f))
                off=np.random.default_rng(s+2000000).normal(size=n)*(.04*np.pi)
                for d in range(5 if n<=12 else 3):
                    dx=np.random.default_rng([s+3000000,d]).normal(size=x.shape)*.08 if d else np.zeros_like(x)
                    for i,(a,b,c) in enumerate(x+dx):
                        sites.append(dict(s=s,d=d,i=i,x=a,y=b,z=c,offset=off[i]))
                for i,j in combinations(range(n),2):
                    edges.append(dict(s=s,i=i,j=j,w=W[i,j],J=J[i,j]))
                a,b=schedule(s,5,.25,0)
                for l in range(5):pulses.append(dict(s=s,layer=l+1,gamma=a[l],beta=b[l]))
                kept+=1
                if kept=={10:8,12:8,14:2,18:1}[n]:break
            else:raise ValueError((n,f))
            print(n,f,kept,z+1,flush=True)
    for k,t in zip(['graphs','attempts','sites','edges','pulses'],[graphs,attempts,sites,edges,pulses]):save(k,t)
if __name__=='__main__':generate()
