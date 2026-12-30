"""Recompute the four predeclared graph-level tests and the controls."""
import csv
from collections import defaultdict
from pathlib import Path
import hashlib
import numpy as np
out=Path("out_quantum_stage5")
for line in (out/"LOCK.sha256").read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256((out/name).read_bytes()).hexdigest()==digest
assert digest=="f5916b8ac6f626ff644d4925d3006c5a444d8bd610e24b7b89f1f03c594402bc"
def read(name):
    with (out/(name+".csv")).open() as f:
        return [{k:(x if k=="arm" else float(x) if x else None) for k,x in row.items()} for row in csv.DictReader(f)]

def save(name,rows):
    with (out/(name+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def group(rows,*keys):
    d=defaultdict(list)
    for r in rows:
        d[tuple(r[k] for k in keys)].append(r)
    return d

def avg(rows,k):
    return float(np.mean([r[k] for r in rows if r[k] is not None]))

def means(rows,keys,fields):
    return [dict(zip(keys,key))|{k:avg(rs,k) for k in fields.split()} for key,rs in group(rows,*keys).items()]

def table(rows,fields):
    for r in rows:
        print(" ".join(str(round(r[k],6)) if type(r[k]) is float else str(r[k]) for k in fields.split()))

def run():
    keys=["seed","n","f","p","arm"]
    tr=group(read("trace")+read("control"),*keys)
    noise=group(read("noise"),*keys)
    assert len(tr)==len(noise)==384 and set(tr)==set(noise)
    scale={r["seed"]:r["s"] for r in read("graphs")}
    fields="nominal readout t40 t80 lost raw joint pos amp det deco"
    summary=[]
    for key,rs in noise.items():
        seed,n,f,p,arm=key
        records=tr[key]
        assert len(records)==(1 if arm=="X0" else 64)
        T=.1+.15*p+2/scale[seed]
        times=["%s%d"%(c,j) for j in range(1,int(p)+1) for c in ("g","b")]
        assert max(abs(sum(r[x] for x in times)+.1-T) for r in records)<1.e-10
        assert [r["trial"] for r in rs]==list(range(1,97))
        r=max(records,key=lambda r:r["Q"])
        assert abs(r["Q"]-avg(rs,"nominal"))<1e-10
        assert sum(x["pos"] is not None for x in rs)==24
        assert all(abs(x["t40"]-x["nominal"])<1e-9 for x in rs)
        summary.append(dict(zip(keys,key))|dict(T=T,code=r["code"],first=records[0]["Q"])|
                       {k:avg(rs,k) for k in fields.split()})
    save("panel",summary)
    perf=means(summary,["p","arm"],"T first "+fields)
    save("performance",perf)
    table(perf,"p arm first nominal t80 joint")
    by=group(summary,"seed","n","f")
    units=list(by)
    strata=defaultdict(list)
    for i,(_,n,f) in enumerate(units):
        strata[n,f].append(i)
    assert sorted(map(len,strata.values()))==[4]*6
    rng=np.random.default_rng(351229)
    idx=np.column_stack([rng.choice(v,size=(10000,len(v))) for v in strata.values()])
    tests=[]
    for label,a,b,metric,fonly in [
        ("H1","A","B","nominal",0),("H2","P","B","nominal",2),
        ("H3","C","A","joint",0),("H4","X","A","joint",0),
        ("alt","X","Z","joint",0),("altplus","X","Zplus","joint",0),
        ("flip","X","X0","joint",0),("H1noise","A","B","joint",0),
        ("H2noise","P","B","joint",2),("continue","Zplus","A","joint",0)]:
        gains=[];mc=0
        for seed,n,f in units:
            if fonly and f!=fonly:
                gains.append([np.nan,np.nan])
                continue
            pair=[]
            for p in (3,5):
                x=noise[seed,n,f,p,a];y=noise[seed,n,f,p,b]
                vals=np.array([i[metric]-j[metric] for i,j in zip(x,y)])
                pair.append(vals.mean())
                mc+=vals.var(ddof=1)/len(vals)
            gains.append(pair)
        g=np.array(gains);d=g.mean(1)
        N=int(np.isfinite(d).sum())
        alpha=.05/8 if label in ("H1","H2","H3","H4") else .025
        low,high=np.quantile(np.nanmean(d[idx],axis=1),[alpha,1-alpha])
        tests.append(dict(test=label,diff=a+"-"+b,metric=metric,N=N,mean=np.nanmean(d),
                          lower=low,upper=high,pos=int(sum(d>1e-10)),neg=int(sum(d< -1e-10)),
                          p3=np.nanmean(g[:,0]),p5=np.nanmean(g[:,1]),mcse=np.sqrt(mc)/(2*N)))
    save("tests",tests)
    for d in tests:
        print(d["test"],*(round(float(d[k]),7) for k in "mean lower upper pos neg p3 p5 mcse".split()))
    spec=read("spectra")
    assert len(spec)==192
    save("layers",means(spec,["p","arm","layer"],"even gap before F leak excess costgap costF mixgap mixF zz k4 Q"))
    for v in read("verification"):
        assert max(v[k] for k in ("nominal_error","trajectory_error","readout_error"))<1e-9
if __name__=="__main__":
    run()
