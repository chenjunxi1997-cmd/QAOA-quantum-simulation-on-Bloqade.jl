"""Post-hoc uniform radial tolerance for the locked, detuning-compensated bank."""
import csv
from collections import defaultdict
from pathlib import Path
out=Path("out_quantum_stage4")
def read(name):
    with (out/(name+".csv")).open() as f:
        return list(csv.DictReader(f))

total=defaultdict(float)
for r in read("graphs"):
    total[r["seed"],r["kind"]]+=float(r["J"])
groups=defaultdict(list)
for r,t in zip(read("reference"),read("forecast"),strict=True):
    assert all(r[k]==t[k] for k in ("seed","kind","p","arm","alpha"))
    groups[r["seed"],r["kind"],r["p"]].append((r,float(t["T"])))
rows=[]
for (seed,kind,p),rs in groups.items():
    assert len(rs)==6
    m=total[seed,kind]
    q=lambda r:float(r["Q"])
    side=max(rs,key=lambda z:q(z[0]))[0]["arm"]
    # Sufficient if one fixed winning candidate dominates all rivals.
    margin=max(min((q(r)-q(t))/(m*(a+b)) for t,b in rs if t["arm"]!=side)
               for r,a in rs if r["arm"]==side)
    radius=1-(1+margin)**(-1/6)
    for e,k in [(-.005,"shrink"),(.005,"expand")]:
        for r,a in rs:
            assert abs(float(r[k])-q(r))<=a*m*abs((1+e)**(-6)-1)+1e-10
        if radius>abs(e):
            assert max(rs,key=lambda z:float(z[0][k]))[0]["arm"]==side
    rows.append(dict(seed=seed,kind=kind,p=p,arm=side,radius=radius))
assert len(rows)==256
with (out/"bounds.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
for e in [.0001,.0005,.001,.005]:
    print(e,sum(r["radius"]>e for r in rows))
