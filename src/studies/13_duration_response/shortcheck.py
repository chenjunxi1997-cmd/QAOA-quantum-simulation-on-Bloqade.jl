"""Independent check of the short-time baseline by multiplying Taylor series
of complete analytic segments in the occupation basis."""
from predict import *
from scipy.sparse import diags,csr_matrix
from scipy.sparse.linalg import expm_multiply
from math import factorial
s=read('graphs').iloc[0].s
e=read('edges');e=e[e.s==s]
n=10;b=np.arange(1<<n)
occ=(b[:,None]>>np.arange(n))&1
i,j=e.i.values,e.j.values
A=4*e.J.values
det=(np.bincount(i,A,minlength=n)+np.bincount(j,A,minlength=n))/2
P=-1j*diags((occ[:,i]*occ[:,j])@A-occ@det+A.sum()/4)
C=(occ[:,i]^occ[:,j])@e.w.values/e.w.sum()
L=csr_matrix(P.shape,dtype=float)
for k in range(n):
    idx=b[occ[:,k]==0];L+=csr_matrix((np.ones(len(idx)),(idx+2**k,idx)),shape=P.shape)
X=-7.85j*(L+L.T);Y=2.5*np.pi*(L-L.T)
w=np.zeros(len(b),complex);w[0]=1.
w=expm_multiply(.1*(P+Y),w)
def cubic(w,sign,u):
    R=.105*(P+sign*X)
    v=np.zeros((len(w),4),dtype=complex);v[:,0]=w
    for A in [R,u/12*P,R,(.25-u/6)*P,R,u/12*P,R]:
        t=v.copy()
        for j in [1,2,3]:
            t=A@t/j
            v[:,j:]+=t[:,:4-j]
    return v
old=pd.read_csv('summary/short.csv')
err=[]
for row in old[old.s==s].itertuples():
    x=row.k/4
    y=expm_multiply((.25+row.a*(2-x))*P,expm_multiply(.15*(P+X),expm_multiply(x*P,w)))
    v=cubic(y,1-2*row.q,1)-cubic(y,1-2*row.q,0)
    assert np.max(abs(v[:,:3]))<1e-10
    err.append(abs(2*np.vdot(y,C*v[:,3]).real-row.cubic))
print(len(err),max(err))
assert len(err)==32 and max(err)<1e-10
