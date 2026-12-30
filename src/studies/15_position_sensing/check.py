from common import *
from scipy.integrate import quad
from scipy.special import ndtr
from policies import risk
def verify_layouts():
    prev=set(pd.read_csv('past.csv').digest);assert len(prev)==257
    seen=set(prev)
    for path in [D,Path('holdout/data')]:
        e=read('edges',path);g=read('graphs',path);v=read('sites',path)
        q=read('attempts',path)
        assert set(q[q.keep==1].s)==set(g.s) and len(g)==q.keep.sum()
        for u in g.itertuples():
            z=e[e.s==u.s].sort_values(['i','j'])
            sig=hashlib.sha256(z.w.values.astype('<f8').tobytes()).hexdigest()
            assert sig not in seen;seen.add(sig)
            x=v[v.s==u.s].sort_values('i')[['x','y','z']].to_numpy()
            n=u.n;A=np.zeros((n,n))
            A[z.i,z.j]=(z.w>0);A+=A.T
            assert np.min(np.linalg.matrix_power(np.eye(n)+A,n))>0
            assert any(np.trace(np.linalg.matrix_power(A,j))>0 for j in range(3,n+1,2))
            if u.f==5:assert (A.sum(0)==3).all()
            assert abs(z[z.w>0].w.mean()-.75)<1e-14
            assert np.max(abs(coupling(x)[z.i,z.j]-z.J))<1e-12
            assert z[z.w>0].J.min()>z[z.w==0].J.max()
            keep=q[(q.panel==u.panel)&(q.n==u.n)&(q.f==u.f)].sort_values('s')
            assert keep.keep.iloc[-1]==1 and (keep.keep==(keep.sep>0)).all()
        y=read('nominal',path)
        print(path,len(g),len(q),'gradient checks',y.fd.count()*64,'nominal and fd max',y.nominal_err.max(),y.fd.max())
    print('distinct new',len(seen)-len(prev))
def verify_risk():
    # Direct one-dimensional quadrature of conditional sign risk
    errs=[]
    for a in [0.,.05,.2,.7,1.,2.,3.,5.,8.]:
        for p in [0.,.01,.1,.25,.5,.75,.9,.99,1.]:
            if p==0:x=ndtr(-a)
            elif p==1:x=0.
            else:
                g=lambda t:np.exp(-.5*t*t)*ndtr(-abs(a+t*np.sqrt(p))/np.sqrt(1-p))/np.sqrt(2*np.pi)
                x=quad(g,-13,13,epsabs=1e-13,epsrel=1e-13,points=[-a/np.sqrt(p)] if a/np.sqrt(p)<13 else None)[0]
            errs.append(abs(x-risk(np.array([a]),np.array([p]))[0]))
    print('quadrature',len(errs),max(errs));assert max(errs)<1e-11
    p=read('designs')
    for s,g in p.groupby('s'):
        for (tau,k),w in g.groupby(['tau','k']):
            a=w[w.method=='Risk'].iloc[0]
            assert a.lower<=a.model+1e-11 and a.model<=w.model.min()+1e-11
            assert all(int(x).bit_count()==k for x in w[w.method!='Random']['mask'])
    h=read('nominal')
    print(h.groupby('n')[['cpu','trans','torque','phase']].mean())
    print('selection time',read('design_time').groupby('n').cpu.mean())
    print('gold cost per displaced geometry',(read('truth').cpu/read('truth').draws).groupby(read('truth').n).mean())
    d=read('curve',out)
    print(d[(d.tau==.02)&(d.method=='Risk')][['n','k','model','lower','error','sw_err','peak_err','loss','simulated_active']].to_string(index=False))
if __name__=='__main__':
    verify_layouts();verify_risk()
