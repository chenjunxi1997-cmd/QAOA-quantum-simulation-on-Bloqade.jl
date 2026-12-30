from pathlib import Path
import numpy as np
from collections import defaultdict
import csv

p=Path("out_quantum_stage2/lock")
def load(name):
    return np.genfromtxt(p/(name+".csv"),delimiter=",",names=True)
g=load("geometry")
x=load("frozen")
o=load("observed")
assert len(x)==len(g)==36 and np.array_equal(x["seed"],g["seed"])
assert len(o)==3888 and len(set(o["seed"]))==36
groups=defaultdict(list)
gap=[]
for i,r in enumerate(g):
    groups[r["n"],r["family"]].append(i)
    v=o[o["seed"]==r["seed"]]
    assert len(set(zip(v["k"],v["l"])))==108
    gap.append(max(v["score"][v["k"]<=10])-max(v["score"][v["k"]>10]))
actual=np.array(gap)
rng=np.random.default_rng(281209)
idx=np.column_stack([rng.choice(v,size=(10000,len(v))) for v in groups.values()])
assert idx.shape==(10000,36) and len(groups)==6
err={}
for k in ["S","K","control","physical"]:
    val=x[k]
    err[k]=abs(val-actual)
    print(k,"mae",err[k].mean(),"correct",sum(val*actual>0),"regret",np.mean(np.maximum(-np.sign(val)*actual,0)))
gain=err["control"]-err["physical"]
print("gain",gain.mean(),np.quantile(gain[idx].mean(axis=1),[.025,.975]),sum(gain>0))
print("short winners",sum(actual>0),"missed",g["seed"][actual*x["physical"]<0],actual[actual*x["physical"]<0])
q=3*g["r0"]-8*g["r25"]+6*g["r50"]
delta=g["r0"]-g["full"]
geomerr=abs(q-g["full"])
print("geometry",abs(delta).mean(),abs(2*g["r50"]-g["r0"]-g["full"]).mean(),geomerr.mean(),sum(geomerr<abs(delta)))
for k in ("n","family","scale"):
    for v in np.unique(g[k]):
        a=g[k]==v
        print(k,v,sum(a),err["control"][a].mean(),err["physical"][a].mean(),
              sum(x["physical"][a]*actual[a]>0),geomerr[a].mean())
with (p/"paired.csv").open("w",newline="") as out:
    w=csv.writer(out)
    w.writerow(["seed","n","family","scale","actual","control","physical","gain","loss","predicted_loss"])
    w.writerows(zip(g["seed"],g["n"],g["family"],g["scale"],actual,x["control"],x["physical"],gain,delta,g["r0"]-q))
