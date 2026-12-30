"""Prespecified graph-level analysis. No fitting or test-dependent shifts."""
from pathlib import Path
from collections import defaultdict, Counter
import csv, hashlib
import numpy as np

p=Path("out_quantum_stage3")
for line in (p/"PREDICTIONS.sha256").read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest

def load(name):
    with (p/(name+".csv")).open() as f:
        return list(csv.DictReader(f))

def save(name,rows):
    with (p/(name+".csv")).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def indexed(name):
    table=defaultdict(list)
    for r in load(name):
        table[r["seed"]].append(r)
    return table

meta={r["seed"]:r for r in load("attempts") if r["status"]=="accepted"}
geom=indexed("geometry")
grid=indexed("grid")
graphs=indexed("graphs")
arms=("free","bounded","gnn","transfer","linear")
control={(r["seed"],r["kind"]):r for r in load("schedules")}
pred=load("frozen")
assert len(pred)==len(meta)==54 and len(control)==270
paired=[]
individual=[]
strata=defaultdict(list)
for ix,r in enumerate(pred):
    i=r["seed"]
    m=meta[i]
    n=int(m["n"])
    family=int(m["family"])
    strata[n,family].append(ix)
    A=np.zeros((n,n))
    J=A.copy()
    for edge in graphs[i]:
        u,v=int(edge["i"])-1,int(edge["j"])-1
        A[u,v]=A[v,u]=float(edge["w"])
        J[u,v]=J[v,u]=float(edge["J"])
    adj=(A>0).astype(int)
    triangles=int(np.trace(adj@adj@adj)//6)
    assert np.min(np.linalg.matrix_power(np.eye(n,dtype=int)+adj,n))>0
    assert any(np.trace(np.linalg.matrix_power(adj,k))>0 for k in range(3,n+1,2))
    assert np.min(J[A>0])>np.max(J[A==0])
    assert abs(A[A>0].mean()/.75-float(r["scale"]))<1e-10
    eta=J[A==0].sum()/J[A>0].sum()
    assert len({(z["k"],z["l"]) for z in grid[i]})==len(grid[i])==108
    peaks=[max((z for z in grid[i] if (int(z["k"])<=10)==left),
               key=lambda z:float(z["score"])) for left in [True,False]]
    actual=float(peaks[0]["score"])-float(peaks[1]["score"])
    a=dict(seed=i,n=n,family=family,law=m["law"],scale=float(m["scale"]),
           edges=adj.sum()//2,maxdeg=adj.sum(1).max(),triangles=triangles,eta=eta,
           actual=actual,short_k=peaks[0]["k"],long_k=peaks[1]["k"])
    for model in ["shift","comm","control","physical"]:
        val=float(r[model])
        a[model]=val
        a[model+"_err"]=abs(val-actual)
        a[model+"_ok"]=int((val>=0)==(actual>=0))
        a[model+"_regret"]=abs(actual)*(1-a[model+"_ok"])
    a["h1"]=a["control_err"]-a["physical_err"]
    assert len(geom[i])==5 and {z["kind"] for z in geom[i]}==set(arms)
    scores=[]
    for z in geom[i]:
        tag=z["kind"]
        v,w,b,c,d,e=[float(z[k]) for k in ["local0","local1","q0","q25","q50","q1"]]
        assert all(0<=t<=1 for t in (v,w,b,c,d,e))
        loss=b-e
        quad=-2*b+8*c-6*d
        linear=2*(b-d)
        local=v-w
        row=dict(seed=i,n=n,family=family,law=m["law"],kind=tag,T=float(control[i,tag]["T"]),
                 width=int(z["maxsize"]),eta=eta,loss=loss,quad=quad,linear=linear,local=local,
                 e0=abs(loss),eq=abs(quad-loss),el=abs(linear-loss),eh=abs(local-loss),
                 h2=abs(loss)-abs(quad-loss),h3=abs(loss)-abs(local-loss),
                 endpoint=abs(w-e),qfull=e,local_sign=int(local*loss>0))
        individual.append(row)
        scores.append(row)
    for k in ["width","loss","e0","eq","el","eh","h2","h3","endpoint"]:
        a[k]=np.mean([z[k] for z in scores])
    paired.append(a)
save("paired",paired)
save("errors",individual)
assert len(strata)==9 and all(len(v)==6 for v in strata.values())
rng=np.random.default_rng(281210)
boot=np.column_stack([rng.choice(s,size=(10000,len(s))) for s in strata.values()])
summary=[]
def test(group,values,alpha):
    y=np.array(values)
    lo,hi=np.quantile(y[boot].mean(axis=1),[alpha/2,1-alpha/2])
    summary.append(dict(test=group,mean=y.mean(),lower=lo,upper=hi,wins=sum(y>1e-10),level=1-alpha))
for k in ("h1","h2","h3"):
    test(k,[r[k] for r in paired],.05/3)
for tag in arms:
    sub=[r for r in individual if r["kind"]==tag]
    for k in ["h2","h3"]:
        test(tag+"_"+k,[r[k] for r in sub],.05)
save("intervals",summary)

def means(sub,keys):
    return {k:np.mean([r[k] for r in sub]) for k in keys.split()}
details=[]
for k in ["all","n","family","law","scale"]:
    for v in (["all"] if k=="all" else sorted({r[k] for r in paired})):
        sub=[r for r in paired if k=="all" or r[k]==v]
        details.append(dict(group=k,value=v,N=len(sub),short=sum(r["actual"]>0 for r in sub),
            **means(sub,"triangles maxdeg eta shift_err comm_err control_err physical_err shift_ok comm_ok control_ok physical_ok control_regret physical_regret h1 e0 eq el eh h2 h3")))
save("groups",details)
byarm=[]
for kind in arms:
    sub=[r for r in individual if r["kind"]==kind]
    byarm.append(dict(kind=kind,**means(sub,"T loss e0 eq el eh h2 h3 endpoint qfull local_sign"),
                      quadwins=sum(r["h2"]>0 for r in sub),localwins=sum(r["h3"]>0 for r in sub)))
save("arms",byarm)
for row in summary[:3]+[details[0]]+byarm:
    print(" ".join(f"{k}={round(float(v),6) if isinstance(v,(float,np.floating)) else v}" for k,v in row.items()))
print("width",Counter(int(r["width"]) for r in paired))
print("failed signs",[(r["seed"],round(r["actual"],5)) for r in paired if not r["physical_ok"]])
print("per graph max abs errors")
for k in ("eq","eh"):
    r=max(individual,key=lambda u:u[k])
    print(k,r["seed"],r["kind"],r[k])
check=load("krylov")
assert len(check)==7
for r in check:
    z=next(z for z in geom[r["seed"]] if z["kind"]==r["kind"])
    assert abs(float(z["q1"])-float(r["truth"]))<1e-9 and float(r["error"])<1e-9
print("independent score checks",len(check))
