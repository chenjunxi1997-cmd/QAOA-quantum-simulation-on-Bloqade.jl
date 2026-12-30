"""Verify input locks, data separation, effect sizes and supplement score arrays."""
from common import *
import os
for f in Path('.').glob('*.sha256'):verify(f.stem)
os.chdir('holdout')
for f in Path('.').glob('*.sha256'):verify(f.stem)
os.chdir('..')
panels=[D,Path('holdout/data')]
gs=pd.concat([read('graphs',p) for p in panels])
assert gs.s.nunique()==len(gs)==120
assert gs.groupby('panel').draws.sum().to_dict()=={'M':1200,'X':240,'H':400}
assert gs.groupby(['n','panel','f']).size().tolist()==[5]*5+[10]*5+[5]*5+[4]*5
z=pd.concat([read('nominal',p) for p in panels])
assert z.fd.count()==20 and z.fd.max()<1e-7
assert z[['trans','torque','phase','nominal_err','norm_err']].max().max()<1e-9
ode=read('ode')
assert len(ode)==40 and ode.error.max()<1e-10
for v in read('graphs').itertuples():
    a=np.load(D/('truth_%d.npz'%v.s))['truth']
    assert a.shape==(v.draws,8,8) and np.isfinite(a).all() and a.min()>=0 and a.max()<=1
    pr=np.load(D/('pred_%d.npz'%v.s))
    assert pr['best0'].shape==(1<<v.n,v.draws,8)
    assert (pr['best1'][-1]==pr['linear'].argmax(-1)).all()
    assert np.max(abs(a.max(-1)-np.take_along_axis(a,a.argmax(-1)[...,None],axis=-1).squeeze(-1)))<1e-13
p=panels[1]
rx=read('replica',p)
assert len(rx)==6400
names=['Zero','Small','Risk','Random','Strength','Gap','Score','All']
for v in read('graphs',p).itertuples():
    mat=np.load(p/('check_%d.npz'%v.s))['values']
    assert mat.shape==(8,19,8,8) and np.isfinite(mat).all()
    truth=mat[:,0];ix=truth.argmax(-1);y=ix<4
    q=rx[rx.s==v.s].sort_values('rep')
    nom=np.load(p/('nominal_%d.npz'%v.s))
    dd=np.array([.08*rng(v.s,3,j).normal(size=(v.n,3))+.02*rng(v.s,4,j).normal(size=(v.n,3)) for j in range(8)])
    expected=(16/17)*dd
    for j,m in enumerate(names):
        for k,est in enumerate(['linear','plug']):
            vals=mat[:,3+2*j+k]
            lab=vals.argmax(-1);b=lab<4
            d=q[(q.method==m)&(q.estimator==est)]
            assert len(d)==8 and all(int(t.mask).bit_count()==t.k for t in d.itertuples())
            if k==0:
                mask=(d['mask'].values[:,None]>>np.arange(v.n))&1
                check=nom['Q']+np.einsum('hkid,rid->rhk',nom['grad'],expected*mask[:,:,None])
                assert abs(check-vals).max()<2e-14
            shortfall=truth.max(-1)-np.take_along_axis(truth,lab[...,None],axis=-1).squeeze(-1)
            for key,metric in [('error',b!=y),('sw_err',switch(b)!=switch(y)),('peak_err',lab!=ix),('loss',shortfall)]:
                assert np.max(abs(metric.mean(1)-d[key].values))<1e-13
            if j in (1,2):
                dis=(mat[:,j].argmax(-1)<4)!=y
                assert (dis.mean(1)==d.disagreement.values).all()
a=read('adaptive_min',out)
assert len(a)==20 and a.lower.mean()>.05 and a.upper.mean()<=a.static.mean()
r=read('curve',out).query("method=='Risk' and tau==.02").set_index(['n','k'])
assert abs(r.loc[(10,5),'error']*9600-440)<1e-8
assert r.loc[(10,1),'lower']>.05>r.loc[(10,2),'model']
assert abs(a.static.mean()-r.loc[(12,2),'model'])<1e-13 and r.loc[(12,3),'model']<.05
t=read('tests',out).query("primary==True")
assert list(t.passed)==[True,True,False]
assert read('bands',out).hi.min()>.05
assert len(read('nonlinear'))==9600
print("PASS: locks, 120 layouts, 2140 reference fields, 40 independent checks, 6400 H records, thresholds and three tests")
