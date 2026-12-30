"""Fit only on archived Stage 2 grid. New predictions use no spectrum or cut optimum."""
import csv, hashlib
import numpy as np
from pathlib import Path
from collections import defaultdict

out=Path("out_quantum_stage3")
old=Path("out_quantum_stage2")
def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def meta(p):
    weights=defaultdict(list)
    for r in read(p/"graphs.csv"):
        w=float(r["w"] if "w" in r else r["w0"])
        if w>0:
            weights[int(r["seed"])].append(w)
    return {i:np.mean(v)/.75 for i,v in weights.items()}

def gaps(rows,cols):
    d=defaultdict(lambda:[[],[]])
    for r in rows:
        d[int(r["seed"])][int(int(r["k"])>10)].append([float(r[k]) for k in cols])
    assert all(len(a)==44 and len(b)==64 for a,b in d.values())
    return {i:np.max(a,axis=0)-np.max(b,axis=0) for i,(a,b) in d.items()}

def create_train():
    # The archived raw ideal zero-cost score is exactly total weight/(2*Cmax).
    # Cancel its historical normalizer before training. No optimum on new graphs.
    raw={int(r["seed"]):2*float(r["raw"]) for r in read(old/"predictions.csv")
         if r["k"]=="0" and r["l"]=="6"}
    a=gaps(read(old/"forecast.csv"),["shift","comm"])
    b=gaps(read(old/"grid.csv"),["score"])
    mu=meta(old)
    assert len(raw)==48
    with (out/"training.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["seed","mean_scale","shift","comm","actual"])
        for i in sorted(raw):
            w.writerow([i,mu[i],*(a[i]/raw[i]),b[i][0]/raw[i]])
if (old/"grid.csv").exists():
    create_train()
t=np.genfromtxt(out/"training.csv",delimiter=",",names=True)
assert len(t)==48
coefs=[]
for tag in ["shift","comm"]:
    A=np.column_stack([np.ones(len(t)),t[tag],t["mean_scale"]])
    c=np.linalg.lstsq(A,t["actual"],rcond=None)[0]
    print(tag,c)
    coefs.append(c)
mu=meta(out)
z=gaps(read(out/"analytic.csv"),["shift","comm"])
assert set(mu)==set(z) and not set(mu)&set(t["seed"])
with (out/"frozen.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["seed","scale","shift","comm","control","physical"])
    for i,(a,b) in z.items():
        w.writerow([i,mu[i],a,b,coefs[0]@[1,a,mu[i]],coefs[1]@[1,b,mu[i]]])
with (out/"coefficients.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(["model","intercept","slope","scale"])
    for tag,c in zip(["shift","comm"],coefs):
        w.writerow([tag,*c])
files=["training.csv","coefficients.csv","graphs.csv","schedules.csv","analytic.csv","frozen.csv"]
(out/"PREDICTIONS.sha256").write_text("".join(hashlib.sha256((out/k).read_bytes()).hexdigest()+"  "+k+"\n" for k in files))
print("prediction count",len(z))
