"""Generate phase-one tables. Run from repository root after verification."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from check import DATA, TOL, signed_rank, check_graphs

D = Path('out_quantum_fix_v1')
series = np.load(DATA / 'series.npz')
gw = series['GW']
diag = json.loads((DATA / 'embed_diag.json').read_text())
gnn = np.minimum(np.round(diag['gnn_round'], 12), 1)
hit = np.isclose(gnn, 1)
eta = np.array(diag['unwanted'])
assert hit.sum() == 10


def table(name):
    return np.genfromtxt(D / name, names=True, delimiter=',', dtype=None, encoding='utf8')


def save(name, header, rows):
    with (D / name).open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(header.split())
        out.writerows(rows)


def ranks(x):
    return np.array([np.sum(x < z) + (np.sum(x == z)+1)/2 for z in x])


def rho(x, y):
    return np.corrcoef(ranks(x), ranks(y))[0, 1]


def rank_sum(x):
    # Exact random allocation of 10 out of 20 ranks, two-sided.
    assert len(set(x)) == len(x) == 20
    counts = np.zeros((11, 211), dtype=np.int64)
    counts[0, 0] = 1
    for j in range(1, 21):
        counts[1:, j:] += counts[:-1, :-j].copy()
    tail = int(min(ranks(x)[hit].sum(), ranks(x)[~hit].sum()))
    return min(1., 2*counts[-1, :tail+1].sum()/counts[-1].sum())


def test(x, y):
    d = x-y
    assert d.shape == (20,)
    nz = d[d != 0]
    return (x.mean(), d.mean(), (d > 0).sum(), (d == 0).sum(),
            signed_rank(nz) if len(nz) else 1.)


def runs(label):
    a = table(label+'/verified.csv')
    nr, depth = (3 if label == 'warm' else 1), (20 if label == 'cold' else 10)
    assert np.max(a['residual']) <= TOL and np.all(a['label'] == label)
    assert list(zip(a['i'], a['r'], a['p'])) == [
        (i, r, p) for i in range(1, 21) for r in range(nr+1) for p in range(1, depth+1)]
    return a.reshape(20, nr+1, depth)


def controls():
    check_graphs()
    a = table('omega.csv')
    assert len(a) == 200 and a['residual'].max() < TOL
    for tag in ('cold_start', 'gnn_warmstart'):
        z = a[a['cond'] == tag]['ra'].reshape(20, 5)
        print(tag, 'omega', z.mean(0), 'wins', sum(z[:, -1] > z[:, 1]))
    a = table('baseline.csv')
    for tag, key in [('cold', 'cold_H15'), ('warm', 'gnnE_H15E'),
                     ('plus', 'gnnold_H15'), ('tqa', 'tqa_H15')]:
        z = a[a['label'] == tag].reshape(20, 5)
        np.testing.assert_allclose(z['stored'].T, series[key], atol=5.1e-5, rtol=0)
        print('base', tag, z['ra'][:, -1].mean(), z['nev'].sum()/20)
    old = table('primary.csv')
    old.sort(order=['tag','r','p','i'])
    x = old[old['tag'] == 'gnn'].reshape(3, 10, 20)
    np.testing.assert_allclose(x['stored'].mean(0), series['gnnE_tlhyb'], atol=TOL, rtol=0)
    print('old/strict', x['stored'][:, -1].mean(), x['raw'][:, -1].mean())
    new = runs('warm')[:, 1:, :].transpose(1, 2, 0)
    rows = []
    for r, k, i in zip(*np.where(abs(x['stored']-x['raw']) > TOL)):
        t = x[r, k, i]
        rows.append((i+1, r+1, k+1, t['stored'], t['raw'], t['archive'] if r == 0 else '', new[r, k, i]['ra']))
    assert len(rows) == 26
    save('changed.csv', 'i r p old raw archive refit', rows)


def main():
    labels = ['cold', 'free', 'warm', 'plus', 'plus02', 'zero', 'e1', 'e3']
    rows = []
    R = {}
    for label in labels:
        a = runs(label)
        y = a[:, 1:]
        R[label] = scores = y['ra'].mean(axis=1)
        print(label, len(a.ravel()), 'max residual', a['residual'].max(),
              'monotonic departures', (np.diff(y['ra'], axis=2) < -TOL).sum())
        for p, z in enumerate(scores.T, 1):
            t = y[:, :, p-1]
            rows.append((label, p, *test(z, gw), z[hit].mean(), z[~hit].mean(),
                         t['T'].mean(), np.median(t['T']), t['popt'].mean(),
                         np.median(t['popt'].mean(1)), y[:, :, :p]['nev'].sum(2).mean(),
                         a[:, 0, :p]['nev'].sum(1).mean(), t['interp'].sum()))
        print(label, 'means', scores.mean(0), 'r1', y[:, 0, -1]['ra'].mean())
    save('depth.csv', 'label p mean diffGW wins ties P GNN_hit_group GNN_miss_group meanT medianT meanPopt medianPopt target_calls source_calls interp', rows)
    c, w = R['cold'][:, -1], R['warm'][:, -1]
    wc = np.maximum(w, c)
    print('rho', rho(c, eta), rho(w, eta), rho(w-c, gnn))
    print('complementarity', sum((w > c) == hit))
    for label, x in [('cold', c), ('warm', w), ('GW', gw)]:
        print(label, 'groups', x[hit].mean(), x[~hit].mean(), rank_sum(x))
    base = table('baseline.csv')
    def b(label):
        return base['ra'][(base['p'] == 5) & (base['label'] == label)]
    tests = [
        ('cold20-GW', c, gw), ('cold10-free10', R['cold'][:, 9], R['free'][:, -1]),
        ('cold5-base5', R['cold'][:, 4], b('cold')), ('cold10-base5', R['cold'][:, 9], b('cold')),
        ('warm5-base5', R['warm'][:, 4], b('warm')), ('warm10-warm3', w, R['warm'][:, 2]),
        ('warm10-GW', w, gw), ('portfolio10-GW', wc, gw),
        ('portfolio3-GW', np.maximum(c, R['warm'][:, 2]), gw),
        ('portfolio10-GNN', wc, gnn), ('cold20-GNN', c, gnn),
        ('negative-positive_eps02', runs('warm')[:, 1, -1]['ra'], R['plus02'][:, -1]),
        ('negative-positive', R['zero'][:, -1], R['plus'][:, -1])]
    pair = runs('warm')[:, 1, :]['ra']
    save('sign.csv', 'p positive negative diff wins ties P',
         [(k+1, x.mean(), *test(y, x)) for k, (x, y) in enumerate(zip(R['plus02'].T, pair.T))])
    for k in ('zero', 'e1', 'e3'):
        tests.append(('eps2_r1-'+k, runs('warm')[:, 1, -1]['ra'], R[k][:, -1]))
    save('tests.csv', 'comparison mean diff wins ties P', [(t, *test(x, y)) for t, x, y in tests])
    save('instances.csv', 'i eta rounded GW base5 cold10 cold20 warm3 warm10 portfolio portfolio_minus_GW',
         zip(range(1, 21), eta, gnn, gw, b('cold'), R['cold'][:, 9], c, R['warm'][:, 2], w, wc, wc-gw))


def samples():
    rows = []
    for label in ('cold', 'warm'):
        a = table(label+'/observables.csv')
        for p in np.unique(a['p']):
            b = a[(a['p'] == p) & (a['k'] == p)].reshape(20, -1)
            np.testing.assert_allclose(b['ra'], runs(label)[:, 1:, p-1]['ra'], atol=1e-8, rtol=0)
            for tag, z in [('r1', b[:, :1]), ('all', b)]:
                q = z['popt'].mean(1)
                rows.append((label, p, tag, q.mean(), np.median(q), sum(q < .03),
                             *(z[k].mean() for k in ('best2', 'best10', 'best100', 'best1000')),
                             z['before'].mean(), z['ra'].mean()))
            print(label, p, 'instance 1 r1', b[0, 0])
    save('sampling.csv', 'label p reps meanPopt medianPopt below003 best2 best10 best100 best1000 before final', rows)


def spectra():
    for label in ('base', 'cold'):
        a = np.concatenate([table(f'tracking/{label}_{i}.csv') for i in range(1, 21)])
        assert len(a) == (100 if label == 'base' else 700)
        print(label, 'product', np.min(a['fidelity']), np.median(a['fidelity']))
        b = a[a['active'] == 1]
        print('exceptions ell', [(int(x['i']), int(x['p']), int(x['k']), int(x['ell']))
                                 for x in b[b['ell'] != 1]][:10], 'total', sum(b['ell'] != 1))
        for p in np.unique(b['p']):
            y = b[b['p'] == p]
            x = y[y['k'] == 1]
            print(label, p, 'active', len(y), 'max energy', y['energy'].max(),
                  'F1', x['F'].min(), x['F'].max(), 'physical1', x['physical1'].min(), x['physical1'].max(),
                  'Fend median', np.median(y[y['k'] == p]['F']))
            if label == 'base':
                # Fig. 4 labels each instance by the *depth-one* landscape,
                # not the first pulse after reoptimizing the entire p=5 chain.
                grid = table('grids.csv')
                g = grid[(grid['label'] == 'cold') & (grid['p'] == 1)]
                np.testing.assert_equal(g['i'], x['i'])
                for group in (x[g['gamma'] <= 1], x[g['gamma'] > 1]):
                    t = y[np.isin(y['i'], group['i'])]
                    print('basin', len(group), 'max energy', max(t['energy']), 'E1', group['energy'])


def supplements():
    folder = 'supplement/'
    cold = runs('cold')[:, 1, -1]['ra']
    warm = runs('warm')[:, 1:, -1]['ra'].mean(1)
    f = json.loads((DATA / 'fusion.json').read_text())
    rows = []
    for line in f['rows'][:9]:
        name = line[0]
        a = table(folder+name+'.csv').reshape(20, 10)
        np.testing.assert_allclose(a['stored'].T, f['out']['R'][name], atol=5.1e-7, rtol=0)
        z = a['ra']
        cost = a['nev'].sum()/20
        rerun = sum((a['failed'] | a['input_changed'])[:, 0])
        if name == 'E0_hyb':  # same schedules as the negative-sign zero-clipping control
            z = runs('zero')[:, 1]['ra']
            cost = runs('zero')[:, 1]['nev'].sum()/20
            rerun = 20
        final = z[:, -1]
        rows.append((name, *z.mean(0)[[0, 2, 4, 9]], final[hit].mean(), final[~hit].mean(),
                     *test(final, warm)[1:], np.maximum(final, cold).mean(), cost,
                     a['failed'][:, 0].sum(), rerun))
    save('fusion_fixed.csv', 'variant p1 p3 p5 p10 hit miss diffWarm wins ties P portfolio calls raw_bad_chains rerun', rows)
    rows = []
    for name in ('C_free', 'W_free', 'C_ann', 'C_annx'):
        a = table(folder+name+'.csv')
        groups = {}
        for m, ip in sorted(set(zip(a['method'], a['interp']))):
            z = a[(a['method'] == m) & (a['interp'] == ip)]
            z.sort(order=['i', 'r', 'p'])
            z = z.reshape(20, 3, 5)
            np.testing.assert_equal(z['p'], np.broadcast_to(np.arange(1, 6), z.shape))
            groups[m] = z
            rows.append((name, m, ip, z['stored'][:, :, -1].mean(), z['ra'][:, :, -1].mean(),
                         z['nev'].sum()/60, z['failed'][:, :, 0].sum(),
                         (z['failed'] | z['input_changed'])[:, :, 0].sum()))
        if name.endswith('_free'):
            z = [groups[m] for m in ['tl_hyb', 'tl_port', 'tl_portp']]
            rows.append((name, 'triple', 0,
                         *(np.max([t[k][:, :, -1] for t in z], axis=0).mean() for k in ('stored', 'ra')),
                         sum(t['nev'].sum() for t in z)/60, '', ''))
    save('ablation.csv', 'set method interp old new calls raw_bad_chains rerun', rows)


def noise():
    arrays = {name: table('noise_'+name+'.csv') for name in ('warm', 'cold')}
    depths = {'warm': [1, 2, 3, 5, 10], 'cold': [1, 2, 3, 5, 10, 15, 20]}
    def get(label, p, s, key='noisy_ro', model='full'):
        a = arrays[label]
        b = a[(a['p'] == p) & (a['scale'] == s) & (a['model'] == model)]
        np.testing.assert_equal(b['i'], np.arange(1, 21))
        assert np.all(b['ntraj'] == 300)
        return b[key]
    def best(label, s, key):
        p = max(depths[label], key=lambda p: get(label, p, s, key).mean())
        return p, get(label, p, s, key)
    rows = []
    for s in [.1, .2, .3, .5, 1., 2.]:
        for key in ('noisy_ro', 'noisy', 'popt'):
            w, x = best('warm', s, key)
            c, y = best('cold', s, key)
            ref = gw if key != 'popt' else np.array([a['gw_popt'] for a in json.loads((DATA/'gw.json').read_text())])
            rows.append((s, key, w, c, y.mean(), *test(x, y), *test(np.maximum(x, y), ref)))
    save('noise_compare.csv', 'scale metric pWarm pCold cold warm diff wins ties P portfolio diffGW winsGW tiesGW PGW', rows)
    rows = []
    for label, ps in depths.items():
        for p in ps:
            def mean(key, model='full'):
                return get(label, p, 1., key, model).mean()
            ideal = mean('ideal')
            rows.append((label, p, mean('T'), ideal, mean('noisy_ro'), mean('popt'),
                         ideal-mean('noisy', 'coh'), ideal-mean('noisy', 'inc'),
                         ideal-mean('ideal_ro'), ideal-mean('noisy_ro')))
    save('losses.csv', 'label p T ideal measured popt coh inc ro full', rows)
    m = get('warm', 3, 1.)
    others = [get(tag, p, 1.) for tag in depths for p in depths[tag] if (tag, p) != ('warm', 3)]
    print('warm p3 vs all other measured schedules, wins', sum(m > np.max(others, axis=0)))
    w, x = best('warm', 1., 'popt')
    c, y = best('cold', 1., 'popt')
    print('lowest warm Popt', [(int(j+1), round(float(z), 6)) for j, z in enumerate(x) if z < .01])
    print('lowest cold Popt', y.min())
    for name, fail in [('warm', 1-x), ('cold', 1-y), ('split', np.sqrt((1-x)*(1-y))),
                       ('GW', 1-np.array([a['gw_popt'] for a in json.loads((DATA/'gw.json').read_text())]))]:
        step = 2 if name == 'split' else 1
        shots = step*np.ceil(np.log(.01)/(step*np.log(fail)))
        print(name, '99% median/max', np.median(shots), shots.max(), 'success 10/100/1000, worst at 1000',
              *[(1-fail**n).mean() for n in (10, 100, 1000)], min(1-fail**1000))


if __name__ == '__main__':
    stages = (controls, main, samples, spectra, supplements, noise)
    for stage in stages:
        if not sys.argv[1:] or stage.__name__ in sys.argv[1:]:
            stage()
