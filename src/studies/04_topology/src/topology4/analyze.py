"""Frozen scores and cluster inference. Requires Python 3 and NumPy."""
import csv
import hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np

out = Path("out_quantum_stage4")
for line in (out/"LOCK.sha256").read_text().splitlines():
    digest, name = line.split()
    assert hashlib.sha256((out/name).read_bytes()).hexdigest() == digest
assert digest == "5b150805c901ccdc00a7d2d54e4cb3073d5f5a3ab96a53027a3a9b2922f9a04f"

def read(name):
    with (out/(name+".csv")).open() as f:
        return [{k:(v if k in ["kind","arm","m"] else float(v) if v else None)
                 for k,v in row.items()} for row in csv.DictReader(f)]

def write(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def avg(rows,k):
    return float(np.mean([r[k] for r in rows]))

def group(rows,*keys):
    d=defaultdict(list)
    for r in rows:
        d[tuple(r[k] for k in keys)].append(r)
    return d

def clusters(rows,k):
    return np.array([avg(v,k) for v in group(rows,"seed").values()])

def estimate(rows,k):
    return clusters(rows,k).mean()

def gap(rows,k):
    return max(r[k] for r in rows[:3])-max(r[k] for r in rows[3:])

def choose(rows,k):
    return max(rows,key=lambda x:x[k])

def tag(r):
    return r["arm"]+str(int(round(r["alpha"]*100)))

forecast=read("forecast")
actual=read("reference")
assert len(actual)==len(forecast)==1536
assert max(r["stateerr"] for r in actual)<1e-9
print("max frame gap, state error",*[max(r[k] for r in actual) for k in ("gap","stateerr")])
for r,a in zip(forecast,actual):
    assert all(r[k]==a[k] for k in ("seed","kind","n","p","arm","alpha"))
    r.update(a)
    assert all(0<=r[k]<=1 for k in ("Q","shrink","expand"))
if (out/"krylov.csv").exists():
    checks=read("krylov")
    assert len(checks)==20
    for v in checks:
        match=[r for r in forecast if all(v[k]==r[k] for k in ("seed","kind","n","p","arm")) and r["alpha"]==1]
        assert len(match)==1 and abs(match[0]["Q"]-v["Q"])<1e-9
    print("independent state max",max(v["error"] for v in checks))

methods=["q1","q2","q3","R","blind"]
panels=[]
for (seed,kind,n,p),rs in group(forecast,"seed","kind","n","p").items():
    assert list(map(tag,rs))==["A90","A100","A110","B90","B100","B110"]
    a,b=rs[1],rs[4]
    best=choose(rs,"Q")
    pred=choose(rs,"R")
    y=gap(rs,"Q")
    rec=dict(seed=int(seed),kind=kind,n=int(n),p=int(p),delta=y,winA=int(y>=0),
             optimum=tag(best),pick=tag(pred),T=pred["T"],baseT=a["T"],oracle=best["Q"],
             base=a["Q"],chosen=pred["Q"],gain=pred["Q"]-a["Q"],mask=b["odd"]-b["Q"],
             single=abs(b["Q"]-b["single"]),dropW=abs(b["Q"]-b["dropW"]),
             dropE=abs(b["Q"]-b["dropE"]),dropN=abs(b["Q"]-b["dropN"]))
    for h in (a,b):
        for k,before,after in [("W","uniform","weights"),("E","weights","edges"),("N","edges","Q")]:
            rec[h["arm"]+k]=h[after]-h[before]
    for k in methods:
        v=gap(rs,k)
        pk=choose(rs,k)
        rec[k+"gap"]=v
        rec[k+"err"]=abs(y-v)
        rec[k+"hit"]=int((y>=0)==(v>=0))
        rec[k+"reg"]=best["Q"]-pk["Q"]
        rec[k+"exact"]=int(tag(pk)==tag(best))
    rec["geometry"]=rec["blinderr"]-rec["Rerr"]
    rec["direct"]=rec["q3reg"]-rec["Rreg"]
    cap=[r for r in rs if r["T"]<=4]
    rec["options"]=len(cap)
    rec["both"]=int(len(set(r["arm"] for r in cap))==2)
    rec["capreg"]=max(r["Q"] for r in cap)-choose(cap,"R")["Q"]
    for k in ("shrink","expand"):
        rec[k+"reg"]=max(r[k] for r in rs)-pred[k]
        rec[k+"gain"]=pred[k]-a[k]
        rec[k+"flip"]=int((gap(rs,k)>=0)!=(y>=0))
    for h in rs:
        rec[tag(h)]=h["Q"]
    panels.append(rec)
write("panels",panels)
assert len(panels)==256
deep=[r for r in panels if r["p"]>1]
rng=np.random.default_rng(241229)
strata=defaultdict(list)
for i,rs in enumerate(group(panels,"seed").values()):
    strata[rs[0]["n"],rs[0]["kind"]=="ring"].append(i)
assert sorted(map(len,strata.values()))==[4]*4+[8]*3
idx=np.column_stack([rng.choice(v,size=(10000,len(v))) for v in strata.values()])
tests=[]
for k,rows in [("mask",[r for r in deep if r["kind"]=="child"]),("geometry",deep),("gain",panels)]:
    byseed=group(rows,"seed")
    val=np.array([avg(byseed[key],k) if key in byseed else np.nan for key in group(panels,"seed")])
    lo,hi=np.quantile(np.nanmean(val[idx],axis=1),[.05/6,1-.05/6])
    tests.append(dict(test=k,mean=np.nanmean(val),lower=lo,upper=hi,positive=sum(val>0),units=len(byseed),passed=int(lo>0)))
    print(tests[-1])
write("tests",tests)
stats=[]
for var,tags in [("all",["all"]),("p",[1,2,3,5]),("kind",["parent","child","ring"]),("n",[12,14,16,18])]:
    for value in tags:
        sample=[r for r in panels if var=="all" or r[var]==value]
        keep=list(panels[0])[8:]
        rec=dict(group=var,value=value,N=len(sample),A=sum(r["winA"] for r in sample),delta=estimate(sample,"delta"))
        rec.update({k:estimate(sample,k) for k in keep})
        if var=="p":
            options=["A90","A100","A110","B90","B100","B110"]
            rec["best_const"]=max(options,key=lambda k:rec[k])
            rec["const_gain"]=rec["chosen"]-rec[rec["best_const"]]
        else:
            rec.update(best_const="",const_gain="")
        stats.append(rec)
        print(var,value,"A",rec["A"],"of",len(sample),*(k+"=%.6f"%rec[k] for k in ("Rerr","q3err","blinderr","Rhit","Rreg","q3reg","gain","T","baseT","const_gain") if rec[k]!=""))
write("summary",stats)
effects=[]
for p in (1,2,3,5):
    ch=[r for r in panels if r["p"]==p and r["kind"]=="child"]
    pa=[r for r in panels if r["p"]==p and r["kind"]=="parent"]
    assert all(a["seed"]==b["seed"] and abs(a["mask"])<1e-10 for a,b in zip(pa,ch))
    dx=[b["delta"]-a["delta"] for a,b in zip(pa,ch)]
    effects.append(dict(p=p,positive=sum(r["mask"]>0 for r in ch),mask=avg(ch,"mask"),
                        shift=np.mean(dx),shiftpos=sum(v>0 for v in dx),parentA=sum(r["winA"] for r in pa),
                        childA=sum(r["winA"] for r in ch),ringA=sum(r["winA"] for r in panels if r["kind"]=="ring" and r["p"]==p)))
    print(effects[-1])
write("effects",effects)
