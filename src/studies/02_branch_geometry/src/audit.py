"""Descriptive stress tests after both outcome tables existed."""
import csv
from pathlib import Path
import numpy as np
from collections import defaultdict

p=Path("out_quantum_stage2")
def read(name):
    return np.genfromtxt(p/(name+".csv"),delimiter=",",names=True)
x=read("paired")
y=read("follow/paired")
assert not set(x["seed"]) & set(y["seed"])
train=read("forecast")
assert len(train)==48*108 and len(y)==30
pred=defaultdict(list)
for tag in ("shift","comm"):
    for seed in x["seed"]:
        subset=train[train["seed"]==seed]
        pred[tag].append(max(subset[tag][subset["k"]<=10])-max(subset[tag][subset["k"]>10]))
assert np.max(abs(np.array(pred["shift"])-x["adj_gap"]))<1e-10
with (p/"calibration.csv").open("w",newline="") as stream:
    writer=csv.writer(stream)
    writer.writerow(["model","offset","slope","scale_coef","mae","correct","regret"])
    for tag in ("shift","comm"):
        a=np.column_stack([np.ones(48),pred[tag],x["scale"]])
        b=np.column_stack([np.ones(30),y[tag+"_gap"],y["scale"]])
        for k in (0,2,3):
            c=np.array([0.,1.,0.])
            if k:
                c[:k]=np.linalg.lstsq(a[:,:k],x["score_gap"],rcond=None)[0]
            m=b@c
            actual=y["score_gap"]
            row=[tag+str(k),*c,np.mean(abs(actual-m)),int(sum(actual*m>0)),
                 np.mean(np.maximum(-np.sign(m)*actual,0))]
            writer.writerow(row)
            print(row[0],*(round(float(v),7) for v in row[1:]))
print("h2 vs transfer",np.mean(x["full"]-x["adaptive1"]),sum(x["full"]>x["adaptive1"]))
print("no flip",np.mean(x["loss"][x["flip_W_F"]==0]),sum((x["flip_W_F"]==0)&(x["loss"]>0)))
print("worst",x["seed"][x["eq"].argmax()],max(x["eq"]))
e=read("suffix")
for i in "12345":
    a,b=e["A"+i],e["B"+i]
    print("suffix",i,a.mean(),b.mean(),sum(a>b))
assert max(abs(e["A1"]-x["short1"]))<1e-10 and max(abs(e["B1"]-x["long1"]))<1e-10
with (p/"energy.csv").open() as stream:
    energy=list(csv.DictReader(stream))
for policy,j in [("short",1),("long",1)]+[("fixed",i) for i in range(1,6)]:
    rows=[r for r in energy if r["policy"]==policy and int(r["layer"])==j]
    es=[float(r["energy"]) for r in rows]
    print("energy",policy,j,len(es),min(es),np.mean(es),max(es),np.median([float(r["fidelity"]) for r in rows]))
assert max(float(r["residual"]) for r in energy)<1e-7
for folder in [p,p/"follow",p/"lock"]:
    with (folder/"graphs.csv").open() as stream:
        gs=defaultdict(list)
        for r in csv.DictReader(stream):
            gs[r["seed"]].append(r)
    for seed,g in gs.items():
        n=int(g[0]["n"])
        f=int(g[0]["family"])
        A=np.zeros((n,n),int)
        for row in g:
            if float(row["w0"])>0:
                i,j=int(row["i"])-1,int(row["j"])-1
                A[i,j]=A[j,i]=1
        assert sorted(A.sum(1))==([3]*n if f==1 else [2,2]+[3]*(n-2))
        assert np.min(np.linalg.matrix_power(np.eye(n,dtype=int)+A,n))>0
        assert any(np.trace(np.linalg.matrix_power(A,k))>0 for k in range(3,n+1,2))
        assert f==1 or np.trace(A@A@A)>0
        for layout in ("J1","J2"):
            assert min(float(r[layout]) for r in g if float(r["w0"])>0)>max(
                float(r[layout]) for r in g if float(r["w0"])==0)
    print("validated",len(gs),"graphs")
