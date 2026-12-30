"""Prespecified paired comparisons with graph-level, stratified resampling."""
import csv
from pathlib import Path
import numpy as np
from collections import defaultdict

p = Path("out_quantum_stage2")
def rows(name):
    with (p/(name+".csv")).open(newline="") as stream:
        return [{k: (v if k in ["policy","model","status"] else float(v) if v else None)
                 for k,v in row.items()} for row in csv.DictReader(stream)]

def write(name, data):
    with (p/(name+".csv")).open("w",newline="") as out:
        obj = csv.DictWriter(out, fieldnames=data[0].keys())
        obj.writeheader()
        obj.writerows(data)

groups = defaultdict(list)
attempts = rows("attempts")
graphs = [r for r in attempts if r["status"]=="accepted"]
assert len(graphs)==48
pred = {(r["seed"],r["k"],r["l"]):r for r in rows("predictions")}
grid = defaultdict(list)
for r in rows("grid"):
    grid[r["seed"]].append({**pred[r["seed"],r["k"],r["l"]],**r})
opt = {}
for r in rows("opt"):
    i = int(r["p"])
    key = r["seed"],r["model"],r["policy"],int(r["interp"]),i
    assert key not in opt and r["calls"]==24+16*(i-1)
    assert abs(r["T"]-.1-sum(r[k+str(j)] for j in range(1,i+1) for k in ("g","b")))<1e-10
    assert .1 <= r["T"] <= 5.2+1e-10
    opt[key]=r
assert len(opt)==48*60
geo = {(r["seed"],r["layout"]):r for r in rows("geometry")}
assert len(geo)==96 and len(pred)==5184
results = []
for ix,r in enumerate(graphs):
    seed = int(r["seed"])
    x = dict(seed=seed,n=int(r["n"]),family=int(r["family"]),scale=r["scale"])
    groups[x["n"],x["family"]].append(ix)
    grid0=grid[seed]
    assert len(set((v["k"],v["l"]) for v in grid0))==108
    x.update(root=grid0[0]["root"],found=grid0[0]["found"])
    for label in ["score","raw","adj"]:
        a,b=[max((v for v in grid0 if (v["k"]<=10)==left),key=lambda v:v[label]) for left in (True,False)]
        x[label+"_gap"]=a[label]-b[label]
        x[label+"_a"]=a["gamma"]
        x[label+"_b"]=b["gamma"]
        if label=="score":
            x.update(mx_a=a["mx"],mx_b=b["mx"],short1=a["score"],long1=b["score"])
        else:
            x[label+"_match"]=int((x["score_gap"]>=0)==(x[label+"_gap"]>=0))
            x[label+"_err"]=abs(x["score_gap"]-x[label+"_gap"])
            x[label+"_loc"]=.5*(abs(x["score_a"]-a["gamma"])+abs(x["score_b"]-b["gamma"]))
            x[label+"_grid_mae"]=np.mean([abs(v["score"]-v[label]) for v in grid0])
    x["h1"]=x["raw_err"]-x["adj_err"]
    for model,policies in [("full",["first","fixed","free","adaptive","short","long"]),
                           ("ideal",["fixed"]),("edges",["fixed"])]:
        for policy in policies:
            for ip in ([1] if model!="full" else [0] if policy in ["long","short"] else [0,1]):
                vals=[opt[seed,model,policy,ip,i] for i in range(1,6)]
                key=policy+str(ip) if model=="full" else model
                v=vals[-1]
                x[key]=v["score"]
                x[key+"_T"]=v["T"]
                x[key+"_mx"]=v["mx1"]
                x[key+"_p1"]=vals[0]["score"]
                x[key+"_active"]=sum(v["b"+str(i)]>0 for i in range(1,6))
                assert min(np.diff([q["score"] for q in vals]))>=-1e-10
    x.update(h2=x["adaptive1"]-x["fixed1"], forced=x["short0"]-x["long0"],
             forced1=x["short0_p1"]-x["long0_p1"], bound=x["fixed1"]-x["free1"],
             first=x["first1"]-x["free1"], interp=x["fixed1"]-x["fixed0"],
             no_ip_bound=x["fixed0"]-x["free0"],opt_loss=x["ideal"]-x["fixed1"])
    for layout in [1,2]:
        y=geo[seed,layout]
        base,full,est=y["r0"],y["full"],y["quad"]
        e0=abs(full-base)
        eq=abs(full-est)
        el=abs(full-(2*y["r50"]-base))
        suffix="" if layout==1 else "_2"
        for k,t in dict(h3=e0-eq,e0=e0,eq=eq,el=el,eq_linear=el-eq,
                        loss=base-full,edge_loss=base-y["edge"],tail_loss=y["edge"]-full,
                        interaction=full-y["edge"]-y["tail"]+base,
                        eta=y["eta"],rel_error=y["rel_error"],alpha=y["alpha"],
                        flip_W_E=int(y["W_of_E"]<1-1e-9),flip_E_F=int(y["E_of_F"]<1-1e-9),
                        flip_W_F=int(y["W_of_F"]<1-1e-9),quad=est,full=full,r0=base).items():
            x[k+suffix]=t
    x["layout_ok"]=int((x["quad"]-x["quad_2"])*(x["full"]-x["full_2"])>0)
    x["eta_ok"]=int((x["eta_2"]-x["eta"])*(x["full"]-x["full_2"])>0)
    x["layout_gain"]=abs(x["full"]-x["full_2"])*(x["layout_ok"]-.5)
    results.append(x)
write("paired",results)
def a(k):
    return np.array([v[k] for v in results])
rng=np.random.default_rng(281207)
boot=np.column_stack([rng.choice(v,size=(10000,len(v))) for v in groups.values()])
summary=[]
for k in ["h1","h2","h3","bound","first","interp","forced","forced1","no_ip_bound","eq_linear",
          "edge_loss","tail_loss","loss","opt_loss","interaction","layout_gain"]:
    val=a(k)
    primary=k in ("h1","h2","h3")
    q=.025/(3 if primary else 1)
    low,high=np.quantile(val[boot].mean(axis=1),[q,1-q])
    summary.append(dict(metric=k,mean=val.mean(),lo=low,hi=high,wins=int(sum(val>1e-10)),
                        ties=int(sum(abs(val)<=1e-10)),level=1-2*q))
    print(k,*(round(float(v),6) for v in list(summary[-1].values())[1:]))
write("summary",summary)
for k in ("n","family","scale","all"):
    for v in np.unique(a(k)) if k!="all" else ["all"]:
        pick=(a(k)==v) if k!="all" else np.ones(48,bool)
        print(k,v,sum(pick),*(round(float(a(h)[pick].mean()),5) for h in
              ("h1","h2","h3","forced","bound","adj_match","loss","eq","layout_ok")))
for k in ("raw_err","adj_err","raw_match","adj_match","raw_loc","adj_loc","raw_grid_mae",
          "adj_grid_mae","root","found","mx_a","mx_b","short1","long1","free0","free1",
          "first0","first1","fixed0","fixed1","adaptive0","adaptive1","short0","long0",
          "ideal","edges","fixed1_T","free1_T","adaptive1_T","short0_T","long0_T",
          "r0","full","e0","el","eq","eq_2","e0_2","eta","rel_error","flip_W_E","flip_E_F",
          "flip_W_F","eta_ok","layout_ok","score_gap","interaction"):
    print(k,round(a(k).mean(),7),round(a(k).min(),6),round(a(k).max(),6),sum(a(k)>0))
