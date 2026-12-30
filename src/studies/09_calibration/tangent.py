"""Mechanism check outside of the four decision tests. No parameter tuning."""
from run import *
from scipy.sparse import diags,csr_matrix,bmat
from scipy.sparse.linalg import expm_multiply
def solve(J,V,W,s):
    n=len(J);N=1<<n
    t=np.arange(N);b=((t[:,None]>>np.arange(n))&1).astype(float);z=1-2*b
    h=((z@J)*z).sum(1)/2;dh=((z@V)*z).sum(1)/2
    c=((b@W)*(1-b)).sum(1)
    plus=csr_matrix((N,N),dtype=complex)
    for j in range(n):
        low=t[(t&(1<<j))==0]
        plus+=csr_matrix((np.ones(len(low)),(low+(1<<j),low)),shape=(N,N))
    def pulse(y,time,field):
        H=diags(h)+field*plus+np.conj(field)*plus.T
        B=bmat([[H,None],[diags(dh),H]],format='csr')
        return expm_multiply(-1j*time*B,y)
    y0=np.zeros(2*N,complex);y0[0]=1.
    y0=pulse(y0,.1,2.5j*np.pi)
    Q=[];dQ=[]
    for k in range(1,9):
        y=y0.copy()
        a,bs=schedule(s,5,k/4,0)
        for l in range(5):
            y[N:]-=1j*a[l]*dh*y[:N]
            y*=np.tile(np.exp(-1j*h*a[l]),2)
            y=pulse(y,bs[l],7.85*np.exp(3j*np.pi/4) if l else 7.85)
        Q.append(abs(y[:N])**2@c)
        dQ.append(2*np.real(np.vdot(y[:N],c*y[N:])))
    return np.array(Q),np.array(dQ)
def run():
    data=[]
    for g in rows('graphs'):
        s,n,f=map(int,g.values())
        if n!=10:continue
        J,W,_=setup(s,0)
        def x(d):
            return np.array([[float(r[j]) for j in 'xyz'] for r in rows('sites') if int(r['s'])==s and int(r['d'])==d])
        X=x(0);U=x(1)-X
        r=X[:,None]-X[None,:];u=U[:,None]-U[None,:]
        V=-6*J*(u*r).sum(2)/((r*r).sum(2)+np.eye(n))
        y,t=solve(J,V,W,s)
        h=np.array([params(s,5,k/4,0,3) for k in range(1,9)])
        def score(a,size=None):return Bank(coupling(X+a*U),W,size).score(h,0)[:,0]
        eps=.0001
        check=(score(eps)-score(-eps))/(2*eps)
        assert np.max(abs(check-t))<2e-8 and np.max(abs(score(0)-y))<1e-10
        def gap(q):return max(q[:4])-max(q[4:])
        def gd(q,d):return d[q[:4].argmax()]-d[4+q[4:].argmax()]
        true_slope=gd(y,t);local_slope=gd(score(0,8),(score(eps,8)-score(-eps,8))/(2*eps))
        for a in [.1,.25,.5,1.]:
            b=score(a);dy=gap(b)-gap(y);di=gap(score(a,8))-gap(score(0,8))
            changed=int((y[:4].argmax()!=b[:4].argmax()) or (y[4:].argmax()!=b[4:].argmax()))
            data.append(dict(s=s,n=n,f=f,t=a,max_grad_error=max(abs(check-t)),G0=gap(y),dG=true_slope,dg8=local_slope,
                    true_change=dy,local_change=di,switch=changed,linear_err=abs(dy-a*true_slope),
                    local_err=abs(di-dy),residual=abs(di-dy-a*(local_slope-true_slope))))
        print(s,'checked',flush=True)
    save('tangent',data)
    import pandas as pd
    t=pd.DataFrame(data)
    print(t.max_grad_error.max())
    print(t.groupby('t')[['linear_err','local_err','residual','switch']].mean())
if __name__=='__main__':run()
