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
    r=np.random.default_rng([10,s,0]);h=n//2
    if f==1:
        free=[0]; e=[]
        for j in range(1,n-1,2):
            i=free.pop(r.integers(len(free)))
            e.extend([(i,j),(i,j+1),(j,j+1)]);free.extend([j,j+1])
        e.append((r.choice(free),n-1))
    else:
        e=[(i,i+h) for i in range(h)]+[(i,i+1) for i in range(n-1) if i!=h-1]
        e.extend((i,i+h+1) if r.integers(2) else (i+1,i+h) for i in r.permutation(h-1)[:2])
    w=np.random.default_rng([10,s,1]).uniform(.5,1,len(e));w*=.75/w.mean()
    W=np.zeros((n,n))
    for (i,j),v in zip(e,w):W[i,j]=W[j,i]=v
    A=(W>0).astype(float)
    assert np.trace(A@A@A)>0 and np.linalg.matrix_power(np.eye(n)+A,n).min()>0 and np.isclose(W.sum(),1.5*len(e))
    i,j=np.triu_indices(n,1)
    k=3*K6*(W[i,j]/K6)**(4/3)
    x0=(np.random.default_rng([10,s,2]).random((n,3))-.5)*((K6/w)**(1/6)).mean()*(n/.7405)**(1/3)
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
    r=np.random.default_rng([10,s,3])
    def prop(k):
        a=r.uniform(.8,1.2,k);return a/a.sum()
    b=np.r_[.15,.42*(np.array([.5,.5]) if p==3 else prop(4))]
    a=np.r_[x,.25+alpha*(2-x),.25*prop(p-2)]
    assert np.isclose(.1+sum(a)+sum(b),1.17+x+alpha*(2-x)) and min(a)>=.04 and max(b)<=.215
    return a,b
if __name__=='__main__':
    graphs=[];attempts=[];sites=[];edges=[];pulses=[]
    for n in [10,12,14,16]:
        for f in (1,2):
            count=0
            for z in range(500):
                s=10000000+1000*n+100*f+z
                W,x,it=make(n,f,s);J=coupling(x)
                sep=J[W>0].min()-J[W==0].max()
                attempts.append(dict(s=s,n=n,f=f,margin=sep,it=it))
                if sep<=0:continue
                graphs.append(dict(s=s,n=n,f=f))
                dx=np.random.default_rng([10,s,4]).normal(size=x.shape)
                for i in range(n):
                    sites.append(dict(s=s,i=i,x=x[i,0],y=x[i,1],z=x[i,2],ux=dx[i,0],uy=dx[i,1],uz=dx[i,2]))
                for i,j in combinations(range(n),2):
                    edges.append(dict(s=s,i=i,j=j,w=W[i,j],J=J[i,j]))
                for p in (3,5):
                    a,b=schedule(s,p,.25,0)
                    for l in range(p):
                        pulses.append(dict(s=s,p=p,layer=l+1,gamma=a[l],beta=b[l]))
                count+=1
                if count==(2 if n==16 else 4):break
            else:raise RuntimeError('quota')
    for key in ['graphs','attempts','sites','edges','pulses']:save(key,locals()[key])
    print(len(graphs),len(attempts))
