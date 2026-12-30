"""Global mixer phase for the calibrated B family. Inputs in rad/us and us."""
import csv
from math import fsum, isfinite, pi
from pathlib import Path


def phase_bits(n, edges, gamma):
    """Return bits in time order, 1 means pi. Each undirected edge occurs once."""
    if type(n) is not int or n < 2:
        raise ValueError("invalid graph size")
    degree = [0]*n
    weights = {}
    for i, j, w in edges:
        if not (0 <= i < j < n and isfinite(w) and w > 0) or (i, j) in weights:
            raise ValueError("expected distinct ordered, zero-based edges with positive weights")
        weights[i, j] = w
        degree[i] += 1
        degree[j] += 1
    if not weights or not all(degree):
        raise ValueError("no isolated sites in this protocol")
    tau = pi/(2*fsum(weights.values())/len(weights))
    majority = 2*sum(d % 2 == 0 for d in degree) > n
    parity = 0
    bits = []
    for t in gamma:
        if not isfinite(t) or t < 0:
            raise ValueError("invalid cost time")
        parity ^= round(t/tau) % 2
        bits.append(parity if majority else 0)
    return bits


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    base = Path("out_quantum_stage4")
    bank = {int(r["p"]):r for r in read(base/"bank.csv") if r["arm"]=="B"}
    for folder in (base,base/"density"):
        graphs = {}
        for r in read(folder/"matching.csv"):
            k = r["seed"],r["kind"]
            n,s,edges = graphs.setdefault(k,(int(r["n"]),float(r["scale"]),[]))
            if float(r["w"])>0:
                edges.append((int(r["i"])-1,int(r["j"])-1,float(r["w"])))
        tests = 0
        for r in read(folder/"phase_pairs.csv"):
            n,s,edges = graphs[r["seed"],r["kind"]]
            p = int(r["p"])
            gamma = [float(bank[p]["g"+str(i)])/s for i in range(1,p+1)]
            bits = phase_bits(n,edges,gamma)
            assert sum(v<<i for i,v in enumerate(bits))==int(r["code"])
            tests += 1
        assert tests==576
        print(folder,tests,"phase settings OK")
        outcomes = {}
        for r in read(folder/"phases.csv"):
            if float(r["e"])==0:
                k = r["seed"],r["kind"],r["p"]
                x = outcomes.setdefault(k,{"A":0.0,"B":0.0})
                x[r["arm"]]=max(x[r["arm"]],float(r["Q"]))
        print("B oracle beats A",sum(v["B"]>v["A"] for v in outcomes.values()),len(outcomes))
    panel = read(base/"panels.csv")
    for p in bank:
        def mean(rs,k):
            return fsum(float(r[k]) for r in rs)/len(rs)
        sub = [r for r in panel if int(r["p"])==p]
        a = [r for r in sub if r["kind"]=="parent"]
        b = [r for r in sub if r["kind"]=="child"]
        print("decomposition",p,mean(a,"A100"),mean(a,"B100"),
              mean(b,"A100")-mean(b,"B100")-mean(b,"mask"),mean(b,"mask"),
              sum(float(r["B100"])+float(r["mask"])>float(r["A100"]) for r in b))
