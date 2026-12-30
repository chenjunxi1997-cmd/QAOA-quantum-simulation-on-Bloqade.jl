"""Recalculate the main conclusions from the released numerical tables."""
import pandas as pd, numpy as np
from pathlib import Path
from design import verify
for key in ('PLAN','input','theory','prediction','refcode','reference'): verify(key)
def read(name,root='summary'):
    return pd.read_csv(Path(root)/(name+'.csv'),float_precision='round_trip')
ref=read('ref','data');cf=read('response','data')
assert (len(cf),len(ref),len(read('nodes','data')))==(7680,34560,42240)
assert len(read('attempts','data'))==161
key=['panel','s','n','f','a','q','k']
d=ref.query("panel=='M' and u==1").merge(cf.query("center==.5"),on=key,validate='one_to_one')
pred=d[['c%d'%k for k in range(9)]].values@(.5**np.arange(9))
assert len(d)==2560 and abs(np.mean(abs(pred-d.truth))-5.41608212e-8)<2e-12
assert abs(np.mean(abs(d.cheb7-d.truth))-2.36992922e-8)<2e-12
t=read('tests')
assert len(t)==4 and t.upper[0]<.002 and (t.lower[1:]>0).all() and t.passed.all()
b=read('bounds')
assert b.fails.sum()==0 and b.query("model=='M8'").uniform_worst.max()<6.50e-5
c=read('coverage').query("model=='M8'")
assert (c.sectors.sum(),c.switches.sum(),c['index'].sum())==(480,240,480)
assert (read('exact')['diff']>0).sum()==120
assert read('both').lo.min()>.01467 and read('both').monotone_grid.sum()==99
r=read('roots');q=read('boundary_checks')
assert len(r)==82 and r['unique'].all() and len(q)==164
assert np.all(np.sign(q.Gplus*q.Gminus)==q.expected)
for endpoint,label in [('start','left'),('end','right')]:
    pairs=r.merge(q,left_on=['s','a',endpoint],right_on=['s','a','u'],validate='one_to_one')
    assert len(pairs)==82 and np.all(pairs[label]==pairs.expected)
    data=pairs[['Q%d%d'%(j,k) for j in (0,1) for k in range(1,9)]].values.reshape(-1,2,8)
    gap=data[:,:,:4].max(2)-data[:,:,4:].max(2)
    assert np.max(abs(gap-pairs[['Gplus','Gminus']].values))<1e-14
    assert np.all(np.sign(np.prod(gap,axis=1))==pairs.expected)
    if endpoint=='start': first=gap
    else:
        changes=(np.sign(gap)!=np.sign(first))
        assert np.all(changes.sum(1)==1) and np.all(changes.argmax(1)==pairs.q)
assert (np.bincount(read('continuous').changes_lower)==[169,62,7,2]).all()
assert read('validation','data').error.max()<1e-10 and read('contour','data').error.max()<1e-10
v=read('short').query("panel=='M'")
assert abs(v.error.mean()-.058947)<1e-6 and abs(v.M8_change_err.mean()-1.106804e-7)<1e-12
print('Audit passed. Four primary tests, 120 graphs, 82 exploratory crossing brackets.')
