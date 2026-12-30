"""One-way identifiers of previously studied labelled targets are supplied separately."""
import hashlib
from analyze import *
def digest(w):
    return hashlib.sha256(w.sort_values(['i','j']).w.values.astype('<f8').tobytes()).hexdigest()
if __name__=='__main__':
    e=read('edges')
    prev=set(pd.read_csv('past.csv').digest);assert len(prev)==224
    attempts=read('attempts');g=read('graphs')
    assert set(attempts[attempts.keep==1].s)==set(g.s) and len(g)==33
    for v in g.itertuples():
        t=e[e.s==v.s];sig=digest(t)
        assert sig not in prev;prev.add(sig)
        assert t[t.w>0].J.min()>t[t.w==0].J.max()
        A=np.zeros((v.n,v.n));A[t.i,t.j]=(t.w.values>0);A=A+A.T
        assert np.min(np.linalg.matrix_power(np.eye(v.n)+A,v.n))>0
        assert any(np.trace(np.linalg.matrix_power(A,j))>0 for j in range(3,v.n+1,2))
        if v.f==5:assert (A.sum(0)==3).all()
        assert abs(t[t.w>0].w.mean()-.75)<1e-14
    print(len(prev)-len(g),'prior targets, no repeats among',len(g),'accepted layouts')
    print(attempts.groupby(['panel','n','f']).keep.agg(['size','sum']).to_string())
