"""Evaluate without treating modified graphs as independent parents."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
p=Path("out_quantum_stage3/pairs")
def rows(name):
    with (p/(name+".csv")).open() as f:
        return list(csv.DictReader(f))

def save(name,data):
    with (p/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)

grid=defaultdict(list)
mat=defaultdict(list)
for r in rows("grid"):
    grid[r["seed"],r["condition"]].append(r)
for r in rows("graphs"):
    mat[r["seed"],r["condition"]].append(r)
parents=defaultdict(dict)
records=[]
for r in rows("frozen"):
    i=r["seed"]
    arm=r["condition"]
    n=int(r["n"])
    A=np.zeros((n,n),int)
    couplings=[[],[]]
    for v in mat[i,arm]:
        u,j=int(v["i"])-1,int(v["j"])-1
        A[u,j]=A[j,u]=int(float(v["w"])>0)
        if u!=j:
            couplings[A[u,j]].append(float(v["J"]))
    assert min(couplings[1])>max(couplings[0])
    assert np.min(np.linalg.matrix_power(np.eye(n,dtype=int)+A,n))>0
    assert any(np.trace(np.linalg.matrix_power(A,k))>0 for k in range(3,n+1,2))
    assert sorted(A.sum(1))==([3]*n if arm=="parent" else [2]*4+[3]*(n-4))
    g=grid[i,arm]
    assert len({(z["k"],z["l"]) for z in g})==len(g)==108
    a,b=[max(float(z["score"]) for z in g if (int(z["k"])<=10)==left) for left in [True,False]]
    rec=dict(seed=i,n=n,condition=arm,scale=float(r["scale"]),slot=int(r["slot"]),actual=a-b)
    for k in ["shift","comm","control","physical"]:
        f=float(r[k])
        rec[k]=f
        rec[k+"_ok"]=int((f>=0)==(a>=b))
        rec[k+"_err"]=abs(f-(a-b))
    rec["gain"]=rec["control_err"]-rec["physical_err"]
    parents[i][arm]=rec
    records.append(rec)
save("results",records)
groups=defaultdict(list)
summary=[]
for i,pair in parents.items():
    a,b=pair["parent"],pair["removed"]
    assert a["slot"]==b["slot"]
    groups[a["n"]].append(len(summary))
    summary.append(dict(seed=i,n=a["n"],parent=a["actual"],removed=b["actual"],
                        delta=b["actual"]-a["actual"],gain=(a["gain"]+b["gain"])/2))
save("parent",summary)
rng=np.random.default_rng(281211)
idx=np.column_stack([rng.choice(v,size=(10000,len(v))) for v in groups.values()])
for k in ["gain","delta"]:
    v=np.array([r[k] for r in summary])
    print(k,v.mean(),sum(v>0),np.quantile(v[idx].mean(axis=1),[.025,.975]))
for tag in ["all","parent","removed",12,16,18]:
    d=[r for r in records if tag in ["all",r["condition"],r["n"]]]
    print(tag,"N",len(d),"actual",np.mean([r["actual"] for r in d]))
    truth=np.array([r["actual"] for r in d])
    for k in ["alwaysA","shift","comm","control","physical"]:
        if tag!="all" and k not in ("control","physical"):
            continue
        est=np.ones_like(truth) if k=="alwaysA" else np.array([r[k] for r in d])
        ok=(truth>=0)==(est>=0)
        den=[sum(truth>=0),sum(truth<0)]
        num=[sum(ok & (truth>=0)),sum(ok & (truth<0))]
        print(k,round(np.abs(truth-est).mean(),6) if k!="alwaysA" else "-",sum(ok),
              *(f"{v}/{w}" for v,w in zip(num,den)),np.mean(np.array(num)/den) if min(den)>0 else "-",
              "regret",np.mean(abs(truth)*(~ok)))
