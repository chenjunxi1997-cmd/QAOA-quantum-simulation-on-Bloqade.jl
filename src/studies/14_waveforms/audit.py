"""Audit archived evidence, including cross-table joins, bounds and measured timings.
No dynamics are required for these checks."""
from analyze import *
def table(n):return pd.read_csv(out/(n+'.csv'),float_precision='round_trip')
for k in ['PLAN','engine','input','extra','Mcoef','Lcoef','Ecoef','Mref','Lref','Eref','bench','timing','suppbench','timing2','calibration','calout']:verify(k)
q=read('Mref')
assert len(q)==6240 and q.norm.max()<1e-10
v=table('endpoints');j=v.query("case in ['LJ','SJ']")
assert len(v)==12480 and len(j)==3840
assert np.max(v.error-v.radius)<0
assert abs(j.error.mean()-4.47273473e-8)<1e-11
c=table('contrasts').query("case in ['LJ','SJ']")
assert len(c)==60 and c.diff_lo.min()>0 and abs(c.ZF.mean()-.054152566)<1e-7
assert np.max(abs(c.TF-c.ZF-c.PZ-c.TP))<1e-11
print('Path fractions',c[['TP','PZ','ZF']].mean()/c.TF.mean())
t=table('tests')
assert len(t)==2 and t.hi.iloc[0]<1e-5 and t.lo.iloc[1]>0 and t.passed.all()
y=table('sectors').query("case in ['LJ','SJ']")
assert y.cert_switch.sum()==240 and (y.actual_switch==y.pred_switch).all() and y.peak_cert.sum()==479
u=table('transfer').query("case in ['LJ','SJ']")
assert u.bad_switch.sum()==32 and u.bad_peak.sum()==73 and abs(u.mae.mean()-.005695475)<1e-7
g=table('large')
assert g.groupby('n').size().tolist()==[32,32,4]
assert (g.error<g.radius).all() and (g.query("n==20").radius>1e-4).sum()==2
r=table('large_sectors')
assert len(r)==4 and r.cert_switch.sum()==4 and r.peak_cert.sum()==8 and r.peak_bad.sum()==0
z=read('ode')
assert len(z)==100 and z.error.max()<1e-10
w=table('fresh')
assert len(w)==90
assert len(read('calibration'))==2880
m=w.groupby(['s','kind']).mae.mean().unstack()
assert sum(m.retuned<m.frozen)==12
a,b=read('scan'),read('scan2')
key=['s','a','q','u','method']
sc=a.merge(b,on=key,validate='one_to_one')
assert len(sc)==3400 and len(b)==4760
assert max(np.max(abs(sc['y%d_x'%k]-sc['y%d_y'%k])) for k in range(1,9))<1e-11
d=a.query("method=='adaptive' and u==0")
assert (d.m==6).sum()==29 and (d.m==8).sum()==11
assert abs((table('bench').set_index('mode').loc['adaptive','calls'])-756.8)<1e-10
for f in ['bench','bench2']:
    h=table(f)
    assert h.sector.sum()==0 and h.query("mode!='C4'").miss.sum()==0
    assert h.query("mode=='adaptive'").unresolved.sum()==0
print('Passed all archive checks.')
