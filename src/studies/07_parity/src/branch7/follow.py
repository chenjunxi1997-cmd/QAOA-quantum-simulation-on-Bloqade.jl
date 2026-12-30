"""Fresh graphs only. No replacement of primary tests."""
import csv,sys,hashlib
import numpy as np
from collections import defaultdict,Counter
from pathlib import Path
D=Path('out_quantum_stage7')
def read(name):
    with (D/(name+'.csv')).open() as f:
        yield from csv.DictReader(f)

def save(name,rows):
    with (D/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

for label in ['FRESH','NOMINATE','EVALUATE']:
    for line in (D/(label+'.sha256')).read_text().splitlines():
        sha,name=line.split()
        assert hashlib.sha256((D/name).read_bytes()).hexdigest()==sha
if '--recomputed' not in sys.argv:
    assert hashlib.sha256((D/'nominate.csv').read_bytes()).hexdigest()=='43eb88fb20a98a1d4074cc29f18381ba12699a0b0979754eb4d11946d3a2ca47'
hold={int(t['seed']):int(t['f']) for t in read('holdout')}
assert not set(hold).intersection(int(r['seed']) for r in read('graphs'))
ids=sorted(hold)
assert [hold[s] for s in ids]==[1]*6+[2]*6
data=defaultdict(list)
for r,t in zip(read('nominate'),read('evaluate'),strict=True):
    assert list(r.values())[:7]==list(t.values())[:7]
    s,p,q,k=map(int,(r[x] for x in ('seed','p','q','k')))
    assert hold[s]==int(r['f'])
    assert abs(float(t['T'])-(3.17 if t['mode']=='fixed' else 1.17+k/8))<1e-10
    key=s,p,r['mode'],q
    data[key].append((k,[float(t['Q']),float(r['mid']),float(r['match'])]))
assert len(data)==144
def gap(rows):
    assert [t[0] for t in rows]==list(range(2,17))
    z=np.array([t[1] for t in rows])
    assert np.all((z>=0)&(z<=1))
    return z[:7].max(axis=0)-z[7:].max(axis=0)
gaps={k:gap(v) for k,v in data.items()}
sub=[]
for s in ids:
    t=dict(seed=s,f=hold[s])
    for p in (3,5):
        a,b=[gaps[s,p,m,0][0]-gaps[s,p,m,4][0] for m in ['cap','fixed']]
        t['cap'+str(p)]=a
        t['fixed'+str(p)]=b
        t['diff'+str(p)]=b-a
    t['F1']=(t['diff3']+t['diff5'])/2
    t['G0'],t['G135'],t['G180']=[gaps[s,5,'cap',q][0] for q in (0,3,4)]
    t['F2']=(t['G0']+t['G180'])/2-t['G135']
    sub.append(t)
save('fresh_contrasts',sub)
out=[]
ix=(np.random.default_rng(681229).integers(6,size=(20000,2,6))+np.array([0,6])[None,:,None]).reshape(-1,12)
for field in list(sub[0])[2:]:
    x=np.array([r[field] for r in sub])
    lo,hi=np.quantile(x[ix].mean(axis=1),[.0125,.9875])
    print(field,'mean / family 1 / family 2 / positive',*(round(v,7) for v in (x.mean(),x[:6].mean(),x[6:].mean())),int(sum(x>0)))
    if field in ('F1','F2'):
        gate=field!='F1' or all(sum(r['diff'+str(p)] for r in sub)>0 for p in [3,5])
        out.append(dict(test=field,mean=x.mean(),lo=lo,hi=hi,positive=sum(x>0),passed=int(lo>0 and gate)))
        print('interval',lo,hi,gate)
save('fresh_tests',out)
print('cap5 signs',Counter(tuple(int(r[k]>=0) for k in ['G0','G135','G180']) for r in sub))
for p in (3,5):
    for m in ('cap','fixed'):
        print('flip',m,p,sum((gaps[s,p,m,0][0]>=0)!=(gaps[s,p,m,4][0]>=0) for s in ids))
for i in [1,2]:
    print('sign hits',i,sum((g[0]>=0)==(g[i]>=0) for g in gaps.values()))
