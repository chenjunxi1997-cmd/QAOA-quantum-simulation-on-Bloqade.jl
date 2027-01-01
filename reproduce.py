"""Verify the corrected release, reanalyze archived scores or unpack one study."""
from pathlib import Path
from contextlib import nullcontext
import argparse, csv, hashlib, io, os, shutil, subprocess, sys, tempfile, zipfile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
BUILD = ROOT / 'build'
TABLES = ROOT / 'results' / 'tables'
SRC = ROOT / 'src'
os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1',
                  PYTHONDONTWRITEBYTECODE='1')
if not __debug__:
    sys.exit('Do not disable assertions for verification.')

def sha(b):
    return hashlib.sha256(b).hexdigest()

def members(d):
    """Read data packs without trusting ZIP paths or duplicate names."""
    seen=set()
    for path in sorted(d.glob('*.zip')) or [None]:
        with zipfile.ZipFile(path) if path else nullcontext() as z:
            read=z.read if z else lambda n:(d/n).read_bytes()
            pairs=[line.split('  ',1) for line in read('SHA256SUMS').decode().splitlines()]
            if z:
                assert sorted(z.namelist())==sorted(['SHA256SUMS']+[n for h,n in pairs]),path
            for digest,n in pairs:
                assert n not in seen and '..' not in Path(n).parts and not Path(n).is_absolute()
                seen.add(n)
                blob=read(n)
                assert sha(blob)==digest,n
                yield n,blob

def study(number):
    return next(d for d in DATA.iterdir() if d.name.startswith('%02d_'%number) and d.name!='01_reassessment')

def create_archive(i,extra=None):
    """Build the data dependency for a historical analysis from the public packs."""
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        checks=[]
        for n,b in members(study(i)):
            z.writestr(n,b)
            checks.append(sha(b)+'  '+n)
        for n,b in (extra or {}).items():
            z.writestr(n,b)
            checks.append(sha(b)+'  '+n)
        z.writestr('SHA256SUMS',chr(10).join(checks)+chr(10))
    return buf.getvalue()

def unpack(d,target):
    target.mkdir(parents=True,exist_ok=False)
    code=SRC/'studies'/d.name
    if code.exists():
        shutil.copytree(code,target,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    for n,b in members(d):
        f=target/n
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_bytes(b)
    if d.name.startswith('10_'):
        (target/'archive').mkdir()
        for i in [8,9]:
            (target/'archive'/('Stage%d_reproducibility.zip'%i)).write_bytes(create_archive(i))
    if d.name.startswith('12_'):
        (target/'archives').mkdir()
        (target/'archives/Stage10_source.zip').write_bytes(create_archive(10,
            {'archive/Stage9_reproducibility.zip':create_archive(9)}))
        (target/'archives/Stage11_source.zip').write_bytes(create_archive(11))
    sums=''.join(sha(f.read_bytes())+'  '+f.relative_to(target).as_posix()+'\n'
                 for f in sorted(target.rglob('*')) if f.is_file())
    (target/'SHA256SUMS').write_text(sums,newline='\n')
    print('Unpacked',d.name,'to',target)

def verify():
    for row in (ROOT/'SHA256SUMS').read_text().splitlines():
        digest,name=row.split('  ',1)
        assert sha((ROOT/name).read_bytes())==digest,name
    with (ROOT/'docs/file_index.csv').open() as fp:
        index=list(csv.DictReader(fp))
    files={(r['study'],r['file']):r['sha256'] for r in index if r['group']=='data'}
    codes=[r for r in index if r['group']=='code']
    for r in codes:
        f=SRC/'studies'/r['study']/r['file']
        assert sha(f.read_bytes())==r['sha256'],f
    total=0
    for name in sorted(set(k for k,n in files)):
        for n,b in members(DATA/name):
            assert files.pop((name,n))==sha(b),(name,n)
            total+=1
            if name=='01_corrected' and (DATA/name/n).is_file():
                assert (DATA/name/n).read_bytes()==b,n
    assert not files
    print('Verified',total,'study data files and',len(codes),'study sources')
    with tempfile.TemporaryDirectory() as tmp:
        target=Path(tmp)/'out_quantum_fix_v1'
        unpack(study(1),target)
        # sha256sum -c must accept the manifest on every platform.
        manifest=(target/'SHA256SUMS').read_bytes()
        assert b'\r' not in manifest and b'\\' not in manifest
        sys.path.insert(0,str(SRC/'correction'))
        import package_results
        package_results.D=target
        package_results.verify()
        import numpy as np
        for label in ('warm','cold'):
            with (target/('noise_'+label+'.csv')).open() as fp:
                cells=list(csv.DictReader(fp))
            with np.load(DATA/'noise'/(label+'.npz')) as z:
                np.testing.assert_array_equal(z['pulse_sha256'],[row['sha256'] for row in cells])
                for name,mean,se in [('ra','noisy','se'),('raro','noisy_ro','se_ro')]:
                    x=z[name]
                    assert x.shape==(len(cells),300)
                    np.testing.assert_allclose(x.mean(axis=1),[float(row[mean]) for row in cells],atol=1e-12,rtol=0)
                    np.testing.assert_allclose(x.std(axis=1,ddof=1)/np.sqrt(300),[float(row[se]) for row in cells],atol=1e-12,rtol=0)
    print('Integrity, pulse and trajectory checks passed.')

def replay():
    import numpy as np
    BUILD.mkdir(exist_ok=True)
    dst=Path(tempfile.mkdtemp(dir=BUILD,prefix='analysis-'))
    print('Analysis directory',dst,flush=True)
    (dst/'archive').mkdir()
    t=dst/'tables'
    t.mkdir()
    for i in [11,13,14,15,16]:
        target=dst/'archive'/('Calibration_16-25.zip' if i==16 else 'Stage%d_source.zip'%i)
        target.write_bytes(create_archive(i))
    shutil.copyfile(TABLES/'predictors.tex',t/'predictors.tex')
    for s in ['reuse','bridge','decisions','tabulate26','audit','extract']:
        cmd=[sys.executable,str(SRC/'analysis'/(s+'.py'))]
        if s=='extract':cmd.append(str(dst))
        subprocess.run(cmd,cwd=dst,check=True)
    import pandas as pd
    for f in sorted(TABLES.iterdir()):
        if f.suffix=='.csv':
            pd.testing.assert_frame_equal(pd.read_csv(t/f.name),pd.read_csv(f),rtol=1.e-10,atol=2.e-13)
        elif f.name!='predictors.tex':
            assert f.read_bytes()==(t/f.name).read_bytes(),f
    with np.load(dst/'observations.npz') as new, np.load(DATA/'pulse_reuse/observations.npz') as old:
        assert set(new.files)==set(old.files)
        for k in old.files:np.testing.assert_allclose(new[k],old[k],atol=1e-13,rtol=1e-12)
    print('Tables and compact arrays reproduced.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['verify','analysis','figures','unpack','all'])
    parser.add_argument('folder',nargs='?',help='Study folder under data/ for unpack')
    args=parser.parse_args()
    if args.action=='unpack':
        if args.folder not in {d.name for d in DATA.iterdir() if d.name[:2].isdigit()}:
            parser.error('Use the exact numbered directory name under data/')
        unpack(DATA/args.folder,BUILD/args.folder)
    if args.action in ('verify','all'):verify()
    if args.action in ('analysis','all'):replay()
    if args.action in ('figures','all'):
        subprocess.run([sys.executable,str(SRC/'plotting/draw.py')],check=True)

