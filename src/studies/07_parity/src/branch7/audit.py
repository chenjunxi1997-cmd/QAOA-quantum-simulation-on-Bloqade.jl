"""Descriptive timing and mechanism audits. No inferential tests."""
from collections import defaultdict
from pathlib import Path
import csv,statistics,hashlib
D=Path('out_quantum_stage7')
def read(name):
    with (D/(name+'.csv')).open() as f:
        yield from csv.DictReader(f)

for name in ['TIMING','PARITY']:
    d,p=(D/(name+'.sha256')).read_text().split()
    assert hashlib.sha256((D/p).read_bytes()).hexdigest()==d
sel={(r['seed'],r['p']):r for r in read('selection') if r['sigma']=='0.0' and r['mode']=='fixed' and r['q']=='4'}
samples=defaultdict(list)
for r in read('timings'):
    method=r['method']
    q=sel[r['seed'],r['p']]['Q' if method=='exact' else method+'_Q']
    assert abs(float(q)-float(r['Q']))<1e-10
    samples[r['n'],r['p'],method].append(float(r['proxy8'])+float(r['verify2']))
assert len(samples)==18 and all(len(t)==6 for t in samples.values())
for n in ('12','16','18'):
    for p in ('3','5'):
        print('serial median seconds',n,p,*[round(statistics.median(samples[n,p,k]),6) for k in ('exact','mid','match')])
groups=defaultdict(list)
for r in read('parity'):
    groups[r['seed'],r['mode'],r['p']].append((float(r['incoherent']),float(r['interference'])))
assert len(groups)==48
# At zero parity coherence pick two winners, then hold fixed while toggling parity.
for mode in ('cap','fixed'):
    moved=0;wrong=0;signerr=0;loss=[]
    for (_,m,p),z in groups.items():
        if m!=mode:
            continue
        def choose(sign):
            return tuple(max(arm,key=lambda i:z[i][0]+sign*z[i][1]) for arm in (range(4),range(4,8)))
        def value(ind,sign):
            i,j=ind
            return z[i][0]-z[j][0]+sign*(z[i][1]-z[j][1])
        original=choose(0)
        exact=[];approx=[]
        for sign in [1,-1]:
            winner=choose(sign)
            moved+=int(original!=winner)
            exact.append(value(winner,sign))
            approx.append(value(original,sign))
            signerr+=int((exact[-1]>=0)!=(approx[-1]>=0))
            loss.append(abs(exact[-1]-approx[-1]))
        wrong+=int((exact[0]*exact[1]<0)!=(approx[0]*approx[1]<0))
    print(mode,'changed /48, sign mistakes /48, flip mistakes /24, MAE',moved,signerr,wrong,statistics.mean(loss))
