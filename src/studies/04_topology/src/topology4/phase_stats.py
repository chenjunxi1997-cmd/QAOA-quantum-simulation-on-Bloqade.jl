"""Recompute the equal-duration contrast and the best fixed-string envelope."""
import csv
from collections import defaultdict
from pathlib import Path
import hashlib
import sys
import numpy as np
density=sys.argv[1:]==["density"]
out=Path("out_quantum_stage4")
if density:
    out=out/"density"
for line in (out/"MATCH.sha256").read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256((out/name).read_bytes()).hexdigest()==digest
assert hashlib.sha256((out/"matching.csv").read_bytes()).hexdigest()==(
    "366e0836c20a3c9749fb1e246453fa471b90f1e0c9f1614134e7b5eae2676e6d" if density else
    "e180c4e6defa608fc170a542fd655ae89327e793695cf5211ddd77550c45cc26")
def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

panels=defaultdict(list)
with (out/"phases.csv").open() as f:
    for r in csv.DictReader(f):
        panels[int(r["seed"]),r["kind"],int(r["n"]),float(r["e"]),int(r["p"])].append(r)
assert len(panels)==48*3*4
mat=defaultdict(list)
data=[]
for (seed,kind,n,e,p),rs in panels.items():
    a,*bs=rs
    assert a["arm"]=="A" and all(r["arm"]=="B" for r in bs)
    code=int(bs[0]["rule"])
    assert code==({1:1,2:1,3:5,5:29}[p] if kind=="few" else 0)
    scores={int(r["code"]):float(r["Q"]) for r in bs}
    assert len(scores)==len(bs) and len({r["T"] for r in bs})==1
    if e==0:
        assert set(scores)==set(range(2**p))
        mat[p].append([scores[j] for j in range(2**p)])
    rec=dict(seed=seed,kind=kind,n=n,e=e,p=p,A=float(a["Q"]),rule=scores[code],
             zero=scores[0],change=scores[code]-scores[0],T=float(bs[0]["T"]),TA=float(a["T"]),
             wins=int(scores[code]>float(a["Q"])),code=code)
    data.append(rec)
save("phase_pairs",data)
def avg(rows,key):
    return np.mean([r[key] for r in rows])
seeds=sorted(set(r["seed"] for r in data))
assert len(seeds)==24
rng=np.random.default_rng(281229 if density else 271229)
idx=np.column_stack([rng.choice(np.arange(i,i+8),size=(10000,8)) for i in [0,8,16]])
summary=[]
effects=[]
for p in (1,2,3,5):
    rows=[r for r in data if r["e"]==0 and r["p"]==p]
    assert [(r["seed"],r["kind"]) for r in rows]==[(i,k) for i in seeds for k in ("few","many")]
    z=np.asarray(mat[p])
    top=np.argmax(z.mean(0))
    dif=(np.array([r["rule"] for r in rows])[:,None]-z).reshape(24,2,-1).mean(1)
    effects.append(dif[idx].mean(1).min(1))
    row=dict(p=p,best=int(top),fixed=z.mean(0)[top],oracle=z.max(1).mean(),
             improvement=dif.mean(0).min(),positive=sum(dif[:,top]>0),
             fewpos=sum(r["change"]>0 for r in rows[::2]),Bwins=sum(r["wins"] for r in rows))
    row.update({k:avg(rows,k) for k in ("rule","zero","A","T","TA")})
    summary.append(row)
save("phase_depth",summary)
lo,hi=np.quantile(np.mean(effects,axis=0),[.025,.975])
delta=avg(summary,"improvement")
print("vs best fixed",delta,lo,hi)
save("phase_test",[dict(mean=delta,lower=lo,upper=hi,passed=int(lo>0))])
for e in (0,-.005,.005):
    rows=[r for r in data if r["e"]==e]
    print(e,*[k+"=%.7f"%avg(rows,k) for k in ("zero","rule","A","change","wins","T","TA")])
