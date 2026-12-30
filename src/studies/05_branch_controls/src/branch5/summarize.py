"""Descriptive follow-ups only. No further hypothesis tests."""
from report import read,save,avg,means,group,table
import numpy as np
x=read("current")
assert len(x)==192
print("max current error",max(r["error"] for r in x))
flow=[]
for (p,a),v in group(x,"p","arm").items():
    first=[r for r in v if r["layer"]==1]
    later=[r for r in v if r["layer"]>1]
    flow.append(dict(p=p,arm=a,q0=avg(first,"Q0"),first=avg(first,"integral"),
                     later=(p-1)*avg(later,"integral"),late_time=(p-1)*avg(later,"beta"),
                     net=p*avg(v,"integral"),back=p*avg(v,"negative")))
table(flow,"p arm q0 first later late_time net back")
save("flow",flow)
f=read("fidelity")
assert len(f)==192
stats=[]
for (p,a),v in group(f,"p","arm").items():
    row=dict(p=p,arm=a)
    for k in ("product","generator"):
        row[k+"min"]=min(r[k] for r in v)
        row[k+"med"]=np.median([r[k] for r in v])
    stats.append(row)
save("fit",stats)
d=read("delay")
assert len(d)==1920
delay=[]
for (a,t),v in group(d,"arm","delay").items():
    delay.append(dict(arm=a,t=t,minimum=min(r["minwindow"] for r in v),hit=sum(r["lost"]>1e-10 for r in v),Q=avg(v,"Q")))
save("timing",delay)
cross=read("cross")
assert len(cross)==1440
for key,rows in group(cross,"seed","t","k").items():
    assert len(rows)==10 and len(set(r["T"] for r in rows))==1
    for r in rows:
        assert abs(.1+sum(r[c+str(i)] for i in range(1,int(r["p"])+1) for c in ("g","b"))-r["T"])<1e-10
for key,rows in group(cross,"p","t","arm").items():
    assert len(rows)==72
res=means(cross,["p","t","arm"],"Q T")
table(res,"p t arm Q")
save("by_time",res)
save("repeats",means(cross,["p","t","k","arm"],"Q T"))
gaps=[]
for (seed,t,k),rs in group(cross,"seed","t","k").items():
    m={(r["p"],r["arm"]):r["Q"] for r in rs}
    gaps.append(dict(seed=seed,t=t,k=k,dA=m[5,"A"]-m[3,"A"],dB=m[5,"B"]-m[3,"B"],
        dP=m[5,"P"]-m[3,"P"],dX=m[5,"X"]-m[3,"X"],dZ=m[5,"Zplus"]-m[3,"Zplus"]))
for t,rows in group(gaps,"t").items():
    for k in ("dA","dB","dP","dX","dZ"):
        print(t,k,avg(rows,k),sum(avg(g,k)>0 for g in group(rows,"seed").values()))
save("depth",gaps)
e=read("exposure")
assert len(e)==9216
best=[]
for key,rows in group(e,"seed","p","arm").items():
    assert len(rows)==64
    r=max(rows,key=lambda a:a["Q"])
    p=int(r["p"])
    b=sum(r["b"+str(i)] for i in range(1,p+1))
    assert abs(b-.15*p)<1e-10
    best.append(r)
save("fixed_best",best)
res=means(best,["p","arm"],"Q")
table(res,"p arm Q")
for p in (3,5):
    rs=[r for r in best if r["p"]==p]
    for b in ("B","P"):
        delta=[]
        for _,z in group(rs,"seed").items():
            m={r["arm"]:r["Q"] for r in z}
            delta.append(m["A"]-m[b])
        print("fixed",p,b,np.mean(delta),sum(x>0 for x in delta))
for p in (3,5):
    rs=[r for r in cross if r["p"]==p and r["t"]==5]
    print("long T",p,"P minus A",[(family,avg([r for r in rs if r["f"]==family and r["arm"]=="P"],"Q")-avg([r for r in rs if r["f"]==family and r["arm"]=="A"],"Q")) for family in (1,2)])
