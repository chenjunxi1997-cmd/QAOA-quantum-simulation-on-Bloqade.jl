"""Cross-check CSV identities and make a portable collection of tables."""
import csv
import hashlib
from pathlib import Path
import struct
import zipfile

D = Path('out_quantum_fix_v1')


def read(file):
    with (D/file).open(newline='') as f:
        yield from csv.DictReader(f)


def key(row):
    return row['label'], int(row['i']), int(row['r']), int(row['p'])


def verify():
    index = {}
    for z in read('pulses.csv'):
        k = key(z)
        assert k not in index
        p = k[-1]
        x = [float(z[f'{a}{j}_us']) for j in range(1, p+1) for a in ('gamma', 'beta')]
        assert hashlib.sha256(struct.pack('<'+'d'*len(x), *x)).hexdigest() == z['sha256']
        assert abs(.1+sum(x)-float(z['T'])) < 1e-10
        index[k] = z
    assert len(index) == 2200
    targets = set()
    for label in sorted({k[0] for k in index}):
        for row in read(label+'/verified.csv'):
            k = key(row)
            if k[2]:
                assert k not in targets and abs(float(row['ra'])-float(index[k]['ra'])) < 5e-7
                targets.add(k)
    assert targets == set(index)
    cells = set()
    for name in ['warm', 'cold']:
        for row in read('noise_'+name+'.csv'):
            k = name, int(row['i']), 1, int(row['p'])
            t = k, row['model'], float(row['scale'])
            assert row['label'] == name and t not in cells and int(row['ntraj']) == 300
            assert row['sha256'] == index[k]['sha256']
            assert abs(float(row['ideal'])-float(index[k]['ra'])) < 5e-7
            assert abs(float(row['T'])-float(index[k]['T'])) < 1e-10
            cells.add(t)
    assert len(cells) == 1920
    print(len(index), 'targets,', len(cells), 'cells, all pulse hashes and ideal scores matched')


def bundle():
    files = sorted(p for p in D.glob('*.csv') if p.name not in {'primary.csv','other.csv','changed.csv','fusion.csv'}) + [D/'grids.npz']
    for name in ['warm', 'cold', 'free', 'zero', 'plus', 'plus02', 'e1', 'e3',
                 'supplement', 'tracking']:
        files.extend(sorted((D/name).glob('*.csv')))
    assert all(f.is_file() for f in files)
    dest = D/'Phase1_results.zip'
    with zipfile.ZipFile(dest.with_suffix('.tmp'), 'w', compression=zipfile.ZIP_DEFLATED) as out:
        lines = []
        for f in files:
            path = f.relative_to(D).as_posix()
            data = f.read_bytes()
            out.writestr(path, data)
            lines.append(hashlib.sha256(data).hexdigest()+'  '+path)
        out.writestr('SHA256SUMS', '\n'.join(lines)+'\n')
    with zipfile.ZipFile(dest.with_suffix('.tmp')) as z:
        assert z.testzip() is None
    dest.with_suffix('.tmp').replace(dest)
    print('packaged', len(files), 'files')


if __name__ == '__main__':
    verify()
    bundle()
