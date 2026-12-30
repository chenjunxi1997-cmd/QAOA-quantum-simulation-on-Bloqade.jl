"""Audit the local Quantum paper artifacts. Exit 1 for inconsistent raw schedules."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

DATA = Path("../QAOA/data")
ROOT = Path("Local-Q3_QAOA_GSM_CSM")
TOL = 5e-7


def signed_rank(d):
    """Exact two-sided Wilcoxon for these untied, nonzero paired differences."""
    if not np.all(np.isfinite(d)) or np.any(d == 0) or len(set(abs(d))) != len(d):
        raise ValueError("Check ties, zeros or nonfinite observations")
    ranks = np.argsort(np.argsort(abs(d))) + 1
    ways = np.array([1])
    for j in ranks:
        ways = np.pad(ways, (j, 0)) + np.pad(ways, (0, j))
    tail = min(ranks[d < 0].sum(), ranks[d > 0].sum())
    return min(1., 2 * ways[:tail + 1].sum() / 2**len(d))


def compare(label, warm, cold, gw):
    portfolio = np.maximum(warm, cold)
    print(label)
    for name, a in [('warm', warm), ('portfolio', portfolio)]:
        d = a - gw
        print(f"  {name} mean={a.mean():.8f} wins={sum(d > 0)} "
              f"diff={d.mean():+.8f} SE={d.std(ddof=1)/np.sqrt(len(d)):.8f} "
              f"P={signed_rank(d):.9g}")


def check_graphs():
    lines = (ROOT / 'instances_n12_inst20_16efd892.txt').read_text().splitlines()
    bits = (np.arange(4096)[:, None] >> np.arange(12)) & 1
    rounded, eta, ground = [], [], []
    for i, line in enumerate(lines):
        if not line.startswith("INSTANCE "):
            continue
        coords, edges, w, pg = [np.array(row.split()[1:], float) for row in lines[i+1:i+5]]
        edges = edges.astype(int).reshape(-1, 2) - 1
        u, v = edges.T
        assert np.all(np.bincount(edges.ravel(), minlength=12) == 3)
        a, b = np.triu_indices(12, 1)
        pos = coords.reshape(12, 3)
        weights = 2*np.pi*862690/4/np.linalg.norm(pos[a]-pos[b], axis=1)**6
        pairs = set(map(tuple, np.sort(edges, axis=1)))
        mask = np.array([(j, k) in pairs
                         for j, k in zip(a, b)])
        assert mask.sum() == 18 and weights[~mask].max() < weights[mask].min()
        cut = (bits[:, u] ^ bits[:, v]) @ w
        optimum = np.argmax((bits[:, a] ^ bits[:, b]) @ weights)
        ground.append(cut[optimum] / cut.max())
        eta.append(weights[~mask].sum()/w.sum())
        rounded.append(((pg[u] > .5) ^ (pg[v] > .5)) @ w / cut.max())
    diag = json.loads((DATA / "embed_diag.json").read_text())
    for k, values in [('gnn_round', rounded), ('unwanted', eta), ('gs_ratio', ground)]:
        np.testing.assert_allclose(values, diag[k], atol=1e-9, rtol=0)
    print("GNN rounding", np.mean(rounded), "optimal", sum(np.isclose(rounded, 1.)))
    print("H_C mismatches", np.where(~np.isclose(ground, 1.))[0]+1)


def noise():
    with (ROOT / "noise_eval_n12_T300_s1_I16efd892.csv").open() as f:
        rows = list(csv.DictReader(f))
    n = {(x['label'], int(x['p']), float(x['scale']), x['model'], int(x['inst'])): x
         for x in rows}
    assert len(n) == len(rows) == 1920
    assert all(int(x['ntraj']) == 300 for x in rows)

    def vals(tag, p, scale, key="ra_noisy_ro", model="full"):
        return np.array([float(n[tag, p, scale, model, i][key]) for i in range(1, 21)])

    for scale in [.1, .2, .3, .5, 1, 2]:
        warm = [1, 2, 3, 5, 10]
        w = max(warm, key=lambda p: vals('gnn', p, scale).mean())
        c = max(warm+[15, 20], key=lambda p: vals('cold', p, scale).mean())
        a, b = vals('gnn', w, scale), vals('cold', c, scale)
        print(f"scale={scale} warm p{w} {a.mean():.7f} cold p{c} {b.mean():.7f} "
              f"wins={sum(a>b)} losses={sum(a<b)} P={signed_rank(a-b):.8g}")
    for tag, p in [('cold', 5), ('cold', 20), ('gnn', 3), ('gnn', 5), ('gnn', 10)]:
        ideal = vals(tag, p, 1, 'ra_ideal').mean()
        print(tag, p, 'T', vals(tag, p, 1, 'T_us').mean(), 'losses',
              [round(ideal-vals(tag, p, 1, key, model).mean(), 7)
               for key, model in [('ra_noisy','coh'), ('ra_noisy','inc'),
                                  ('ra_ideal_ro','full'), ('ra_noisy_ro','full')]])
    w, c = vals("gnn", 3, 1, "popt_ro"), vals("cold", 10, 1, "popt_ro")
    for failure, step in [(1-w, 1), (1-c, 1), ((1-w)*(1-c), 2)]:
        shots = step*np.ceil(np.log(.01)/np.log(failure))
        print("99% median/max", np.median(shots), shots.max(),
              "success at 100", np.mean(1-failure**(100//step)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--other", type=Path)
    args = parser.parse_args()
    check_graphs()
    series = np.load(DATA/"series.npz")
    gw = np.array([x["gw_exp"] for x in json.loads((DATA/"gw.json").read_text())])
    np.testing.assert_allclose(gw, series["GW"], atol=1e-10, rtol=0)
    x = np.genfromtxt(args.replay, delimiter=',', names=True, dtype=None, encoding='utf8')
    x.sort(order=['tag','r','p','i'])
    assert len(x) == 1000
    assert all(np.isfinite(x[k]).all() for k in ["stored", "raw", "clock_ra", "bounded_ra"])
    bad = abs(x["stored"]-x["raw"]) > TOL
    for z in x[bad]:
        print("mismatch", z["tag"], z["i"], z["r"], z["p"], z["stored"], z["raw"])
    print("mismatches", sum(bad))
    for k in ("clock_ra", "bounded_ra"):
        print(k, "max score residual", max(abs(x[k]-x["stored"])))
    for tag, reps, depth, key in [('cold',1,20,'cold_annx'), ('gnn',3,10,'gnnE_tlhyb')]:
        z = x[x['tag'] == tag]
        assert list(zip(z['r'],z['p'],z['i'])) == [(r,p,i) for r in range(1,reps+1)
                                                   for p in range(1,depth+1) for i in range(1,21)]
        shape = (reps, depth, 20)
        recorded = z['stored'].reshape(shape).mean(axis=0)
        np.testing.assert_allclose(recorded, series[key], atol=TOL, rtol=0)
        print(tag, "INTERP", sum(z['interp']), "design", np.unique(z['npts'], return_counts=True))
        first = z[z['r'] == 1]
        for h, k in [('archive','sra'),('apopt','sopt'),('at','st'),('archive','stored')]:
            np.testing.assert_allclose(first[h], first[k], atol=TOL, rtol=0)
        if tag == 'cold':
            cold = recorded[-1]
        else:
            raw = z['raw'].reshape(shape)
            compare("stored", recorded[-1], cold, gw)
            compare("raw", raw[:, -1].mean(axis=0), cold, gw)
            mixed = raw.copy()
            mixed[0] = first['archive'].reshape(depth,20)
            compare("archived r1 + raw r2/r3", mixed[:, -1].mean(axis=0), cold, gw)
            compare("p3", raw[:, 2].mean(axis=0), cold, gw)
            for label, scores in [("stored", recorded), ("raw", raw.mean(axis=0)),
                                  ("archived r1 + raw r2/r3", mixed.mean(axis=0))]:
                delta = scores[4] - series["gnnE_H15E"][4]
                print(label, "warm p5 transfer - layer-wise", delta.mean(), signed_rank(delta))
    ad = json.loads((DATA/"adiabatic_check2.json").read_text())
    schedule = json.loads((DATA/"xfull_cold_tlannx_p20.json").read_text())
    energies = []
    for i, depths in schedule.items():
        for j, (g, b) in enumerate(np.array(depths["20"]).reshape(-1, 2)):
            theta = b*15.7
            branch = round(theta/np.pi)
            size = 15.7*(g+b) + abs(theta - branch*np.pi)
            if size >= .05:
                energies.append(ad[i]["ann20"]["e"][j])
                if branch != 1:
                    print("branch exception", i, j+1, g, b, size)
    assert np.isfinite(energies).all()
    print("retained p20", len(energies), "max relative energy", max(energies))
    noise()
    failed = bool(bad.any())
    if args.other:
        extra = np.genfromtxt(args.other, delimiter=',', names=True, dtype=None, encoding='utf8')
        assert len(extra) == 2660, "Incomplete auxiliary replay"
        assert all(np.isfinite(extra[k]).all() for k in ["stored", "raw", "clock"])
        for k in np.unique(extra['kind']):
            u = extra[extra['kind'] == k]
            mismatch = abs(u['stored']-u['raw']) > TOL
            failed |= bool(mismatch.any())
            last = u[u['p']==max(u['p'])]
            print(k, len(u), sum(mismatch), np.unique(u['i'][mismatch]),
                  'final means', last['stored'].mean(), last['raw'].mean())
    if failed:
        raise SystemExit("Stored scores disagree with pulse durations. Replay by segment before reporting.")


if __name__ == "__main__":
    main()
