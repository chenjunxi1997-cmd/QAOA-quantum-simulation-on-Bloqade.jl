"""From the Phase 1 working directory after rescore.jl. No stochastic draws."""
import csv
from hashlib import sha256
from pathlib import Path
from statistics import mean
import sys
import zipfile

sys.path.insert(0, "quantum_audit")
import package_results

d = Path("out_quantum_fix_v1")
u = Path("out_quantum_reassessment")
archive = d / "Phase1_results.zip"
assert sha256(archive.read_bytes()).hexdigest() == "1775a418014d342a42b968dd6e1d7167f20b81f3ce0409625be7f3ae5d58cd85"
with zipfile.ZipFile(archive) as z:
    sums = z.read("SHA256SUMS").decode().splitlines()
    for line in sums:
        digest, name = line.split("  ", 1)
        assert sha256(z.read(name)).hexdigest() == digest
        assert sha256((d / name).read_bytes()).hexdigest() == digest
    print(len(sums), "archive entries match disk")
package_results.verify()


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


g = read(u / "geometry.csv")
b = read(d / "instances.csv")
t = read(u / "replays.csv")
assert len(t) == 200 and len(g) == len(b) == 20
assert [int(r["i"]) for r in g] == [int(r["i"]) for r in b] == list(range(1, 21))
assert max(abs(float(r["realized"]) - float(r["archived"])) for r in t) < 1e-10
out = {}


def save(key, values):
    out[key] = v = list(values)
    assert len(v) == 20
    print(key, f"{mean(v):.7f}", "min/max", round(min(v), 6), round(max(v), 6),
          "optimal", sum(x > 1-1e-10 for x in v) if max(v) < 1.00001 else "-")
    return v


def compare(x, y):
    a, c = out[x], out[y]
    diff = [v-w for v, w in zip(a, c)]
    wins = [i+1 for i, v in enumerate(diff) if v > 1e-10]
    print(x, "vs", y, round(mean(diff), 7), len(wins), "wins", wins)


for k in ("rounded", "rounded_one", "polished", "steps", "random_search", "target_rounded",
          "target_polished", "correlation", "tail_crossing", "unscaled_phase"):
    save(k, (float(row[k]) for row in g))
for k in ("GW", "portfolio"):
    save(k, (float(row[k]) for row in b))
assert max(abs(v-float(r["rounded"])) for v, r in zip(out["rounded"], b)) < 1e-10
for name in ("cold5", "free10", "cold10", "cold20", "warm3", "warm10"):
    group = [[r for r in t if r["label"] + r["p"] == name and r["i"] == str(i)] for i in range(1, 21)]
    reps = ["1", "2", "3"] if name.startswith("warm") else ["1"]
    assert all(sorted(v["r"] for v in rows) == reps for rows in group)
    for k in ("realized", "target", "real_after_one", "real_after_search"):
        v = save(name + "_" + k, (mean(float(row[k]) for row in rows) for rows in group))
        if k == "realized" and name in b[0]:
            assert max(abs(x-float(row[name])) for x, row in zip(v, b)) < 1e-10
for k in ("realized", "target"):
    c = out["cold20_" + k]
    w = out["warm10_" + k]
    v = save("oracle_" + k, map(max, c, w))
    if k == "realized":
        assert max(abs(x-y) for x, y in zip(v, out["portfolio"])) < 1e-10
    print(k, "warm10 > cold20", [i+1 for i in range(20) if w[i] > c[i]])
    compare("cold10_" + k, "free10_" + k)
    compare("warm10_" + k, "warm3_" + k)
for x, y in [("portfolio", "GW"), ("portfolio", "polished"), ("cold20_real_after_search", "polished"),
             ("warm10_real_after_search", "polished"), ("cold20_real_after_one", "rounded_one"),
             ("warm3_real_after_search", "polished"), ("cold20_real_after_search", "random_search")]:
    compare(x, y)
with (u / "paired.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["i"] + list(out))
    for i in range(20):
        writer.writerow([i+1] + [v[i] for v in out.values()])


def phase_check():
    import numpy as np
    raw = Path("Local-Q3_QAOA_GSM_CSM/instances_n12_inst20_16efd892.txt").read_bytes()
    assert sha256(raw).hexdigest() == "6d3ad86dd29bcb97a719fc6d1aaef83708555c439158494dd867a0db887176c1"
    atoms = [np.fromstring(line[6:], sep=" ").reshape(12, 3) for line in raw.decode().splitlines()
             if line.startswith("ATOMS ")]
    grid = {int(row["i"]): float(row["gamma"]) for row in read(d / "grids.csv")
            if row["label"] == "cold" and row["p"] == "1"}
    assert len(atoms) == len(grid) == 20
    z = 1 - 2 * ((np.arange(4096)[:, None] >> np.arange(12)) & 1)
    mx = read(u / "magnetization.csv")
    assert len(mx) == 60
    results = []
    for i, x in enumerate(atoms, 1):
        dist = np.linalg.norm(x[:, None] - x[None, :], axis=2)
        np.fill_diagonal(dist, np.inf)
        J = 2*np.pi*862690/4/dist**6
        delta = -2*z*(z @ J)
        gamma = grid[i]
        phase = gamma*delta
        chi = np.prod(np.cos(2*gamma*J), axis=1).mean()
        assert abs(chi - np.cos(phase).mean()) < 1e-12
        assert abs(abs(delta).mean()-out["unscaled_phase"][i-1]) < 1e-10
        near_pi = (np.cos(phase) <= -np.sqrt(0.5)).mean()
        def chi0(t):
            return np.prod(np.cos(2*t*J), axis=1).mean()
        start = next(step for step in range(1, 2001) if chi0(step/1000) <= 0)
        low, high = (start-1)/1000, start/1000
        for _ in range(38):
            mid = (low+high)/2
            if chi0(mid) > 0:
                low = mid
            else:
                high = mid
        rows = [r for r in mx if int(r["i"]) == i]
        assert [r["protocol"] for r in rows] == ["grid", "cold", "free"]
        assert float(rows[0]["gamma"]) == gamma
        results.append((i, "B" if gamma > 1 else "A", gamma, abs(phase).mean(), chi, near_pi, high, *(float(r["mean_x"]) for r in rows)))
    with (u / "phase.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["i", "basin", "gamma", "mean_abs_phase", "mean_cos_phase", "fraction_pi_pm_pi4",
                         "first_grid_zero_us", "grid_x", "cold10_first_x", "free10_first_x"])
        writer.writerows(results)
    for group in ("A", "B"):
        for j in (3, 4, 5, 6, 7, 8, 9):
            values = [r[j] for r in results if r[1] == group]
            print(group, j, len(values), "positive", sum(v>0 for v in values), min(values), mean(values), max(values))


phase_check()
