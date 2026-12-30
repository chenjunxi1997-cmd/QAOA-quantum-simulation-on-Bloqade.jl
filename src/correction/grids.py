"""Audit the published p=1 grids and summarize the new deep schedules."""
import csv
from pathlib import Path
import numpy as np

root = Path('out_quantum_fix_v1')
orig = np.load('../QAOA/data/landscapes.npz')
G, B = orig['G'], orig['B']
np.testing.assert_allclose(G, np.linspace(0, 3*np.pi, 181))
np.testing.assert_allclose(B, np.linspace(0, 2*np.pi/15.7, 81))
rows = []
grids = {'G': G, 'B': B}
for label, key, depths in [('cold', 'L1_cold', (1, 10, 20)), ('warm', 'L1_gnnE', (1, 3, 10)),
                           ('plus02', 'L1_gnnO_i1', (1,))]:
    for p in depths:
        for i in range(1, 21 if p == 1 and label != 'plus02' else 2):
            name = f'{label}_{i}_{p}'
            z = np.fromfile(root / 'landscape' / (name+'.bin'), dtype=np.float64).reshape(181, 81)
            assert np.ptp(z[:, 0]) < 1e-10
            err = np.nan
            if p == 1:
                old = orig[key] if label == 'plus02' else orig[key][i-1]
                err = np.max(abs(z-old))
                assert err < 5e-7, (label, i, p, err)
            j, k = np.unravel_index(np.argmax(z), z.shape)
            rows.append((label, i, p, z[0, 0], z[j, k], G[j], B[k]*15.7/np.pi,
                         z[G <= 1].max(), z[G > 1].max(), err))
            grids[name] = z
np.savez_compressed(root / 'grids.npz', **grids)
with (root/'grids.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow('label i p bottom grid_max gamma theta_over_pi short_max long_max residual'.split())
    writer.writerows(rows)
print('p=1 max residual', max(x[-1] for x in rows if x[2] == 1))
print('cold p=1 grid wins at gamma>1', sum(x[5] > 1 for x in rows if x[0] == 'cold' and x[2] == 1))
for row in rows:
    if row[2] != 1:
        print(row)
