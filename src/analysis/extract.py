"""Build the compact data file directly from the archived candidate arrays."""
import csv, io, sys, zipfile, hashlib
from pathlib import Path
import numpy as np
base=Path(sys.argv[1])
dest=base
def rd(s,z=None):
    text=z.read(s).decode() if z else (base/s).read_text()
    return list(csv.DictReader(io.StringIO(text)))
def matrix(rows,cols):
    return np.array([[float(r[c]) for c in cols.split()] for r in rows])
a=zipfile.ZipFile(base/'archive/Calibration_16-25.zip')
b=zipfile.ZipFile(base/'archive/Stage13_source.zip')
def array(name):
    with np.load(io.BytesIO(a.read('data/'+name+'.npz'))) as z:return dict(z)
g=sorted([r for r in rd('data/graphs.csv',a) if r['panel']=='M'],key=lambda t:t['s'])
ids=np.array([int(r['s']) for r in g]); n=np.array([int(r['n']) for r in g])
fam=np.array([int(r['f']) for r in g])
assert len(g)==50 and (n==10).sum()==30
truth=[];predict=[];curvature=[];shared=[]
for r in g:
    s=r['s'];t=array('exact_'+s);p=array('pred_'+s)
    q=t['Q0'];corr=q-(4*p['base'][1]-p['base'][0])/3
    truth.append(t['gold']);predict.append(p['main']+corr)
    shared.append([np.broadcast_to(q,t['gold'].shape),p['main']+corr,p['Score']+corr,t['plug'],t['gold']])
    rad=next(z for z in rd('summary/radii.csv',a) if z['s']==s)
    curvature.append([float(rad[x]) for x in ('geo_abs','dynamic_abs')])
truth,predict,shared=map(np.array,(truth,predict,shared))
assert truth.shape==(50,8,8,8)
rows={r['method']:r for r in rd('summary/presentation.csv',a) if r['panel']=='M' and r['n']=='0'}
table=matrix([rows[i] for i in ['Nominal','Linear','Pair','Quadratic','E','AS3','AE','Plug','Score']],'error reversal index loss')
names=['Linear','Pair','Quadratic','E','AS3','AE']
mae=np.array([float(rows[i]['plug_mae']) for i in names])
budgets=matrix(rd('summary/budgets.csv',a),'n sites error lo hi')
order={r['model']:float(r['mae']) for r in rd('summary/metrics.csv',b) if r['panel']=='M'}
orders=np.array([[order[s+str(j)] for j in range(9)] for s in ['M','E']])
def chosen(r):return r['s']=='131250008' and r['a']=='1' and r['q']=='0'
z=sorted([r for r in rd('data/response.csv',b) if chosen(r) and float(r['center'])==0.5],key=lambda t:int(t['k']))
coeff=matrix(z,' '.join('c%d'%j for j in range(9)))
ref=sorted([r for r in rd('data/ref.csv',b) if chosen(r)],key=lambda t:(float(t['u']),int(t['k'])))
direct=matrix(ref,'truth').reshape(9,8)
choice=rd('tables/choice.csv')
losses=np.array([[float(next(r['regret'] for r in choice if int(r['u'])==u and r['method']==name)) for name in ['nominal','AE','Score','plug','known']] for u in (0,1)])
rec=sorted([r for r in rd('tables/reuse.csv') if r['k']=='4'],key=lambda r:(r['u'],r['clock']))
metrics=matrix(rec,'switch mismatch sector within pulse peak hat_pulse')
np.savez_compressed(dest/'observations.npz',ids=ids,n=n,family=fam,truth=truth,predict=predict,shared=shared,
 curvature=curvature,mae=mae,budgets=budgets,table=table,orders=orders,cheb=order['cheb7'],coeff=coeff,direct=direct,losses=losses,metrics=metrics)
print('50 layouts, 400 static fields and 25600 target scores. Rectangular example',coeff.shape,direct.shape)
print('Table',np.round(table*[100,100,100,1000],3))
print(metrics.round(7))
