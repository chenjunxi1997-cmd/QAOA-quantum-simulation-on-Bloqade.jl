"""Separate statistics for FOLLOWUP.md. Fit-free comparison."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

p=Path("out_quantum_stage2/follow")
def rows(name):
    with (p/(name+".csv")).open() as f:
        return list(csv.DictReader(f))

meta=rows("reference")
groups=defaultdict(list)
d=defaultdict(list)
truth={(r["seed"],r["k"],r["l"]):float(r["score"]) for r in rows("observed")}
assert len(truth)==3240
for r in rows("forecast"):
    d[r["seed"]].append(dict(k=int(r["k"]),score=truth[r["seed"],r["k"],r["l"]],
                             shift=float(r["shift"]),comm=float(r["comm"])))
opt={(r["seed"],r["policy"]):r for r in rows("opt") if int(r["p"])==5}
assert len(opt)==90
out=[]
for ix,r in enumerate(meta):
    g=r["seed"]
    groups[r["n"],r["family"]].append(ix)
    x={k:float(v) for k,v in r.items()}
    for tag in ("fixed","scale","adaptive"):
        t=opt[g,tag]
        assert int(t["calls"])==88 and float(t["T"])<=5.2+1e-10
        x[tag+"_R"]=float(t["score"])
    x["adaptive_minus_scale"]=x["adaptive_R"]-x["scale_R"]
    x["adaptive_minus_fixed"]=x["adaptive_R"]-x["fixed_R"]
    x["ref_minus_adaptive"]=x["ref"]-x["adaptive_R"]
    assert len(d[g])==108
    for tag in ("score","shift","comm"):
        a,b=[max(v[tag] for v in d[g] if (v["k"]<=10)==left) for left in [True,False]]
        x[tag+"_gap"]=a-b
        if tag!="score":
            x[tag+"_err"]=abs(a-b-x["score_gap"])
            x[tag+"_match"]=int((a>=b)==(x["score_gap"]>=0))
            x[tag+"_regret"]=(1-x[tag+"_match"])*abs(x["score_gap"])
            x[tag+"_grid"]=np.mean([abs(v[tag]-v["score"]) for v in d[g]])
    x["improvement"]=x["shift_err"]-x["comm_err"]
    out.append(x)
with (p/"paired.csv").open("w",newline="") as f:
    o=csv.DictWriter(f,fieldnames=out[0].keys())
    o.writeheader()
    o.writerows(out)
rng=np.random.default_rng(281208)
idx=np.column_stack([rng.choice(v,size=(10000,len(v))) for v in groups.values()])
for k in list(out[0])[4:]:
    val=np.array([r[k] for r in out])
    print(k,round(val.mean(),7),sum(val>1e-10),np.quantile(val[idx].mean(axis=1),[.025,.975]))
for k in ("n","family","scale"):
    for v in sorted(set(r[k] for r in out)):
        sub=[r for r in out if r[k]==v]
        print(k,v,len(sub),*(round(np.mean([r[h] for r in sub]),6) for h in
                            ("shift_err","comm_err","comm_match","adaptive_minus_scale","adaptive_minus_fixed")))
