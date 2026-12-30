from engine import *
import subprocess,engine
from multiprocessing import Pool
def low():
    for name in ['engine','extension','input']:verify(name)
    src=Path('spin.cpp').read_text()
    assert src.count('t+=mode==2?')==1
    src=src.replace('t+=mode==2?', 'if(mode==2 && !first) h *= t<.15-1e-11 ? .5 : (t-.05)/t;\n        t+=mode==2?')
    subprocess.run('g++ -std=c++17 -O3 -march=native -mprefer-vector-width=512 -fno-math-errno -shared -fPIC -x c++ - -o prep.so'.split(),input=src,text=True,check=True)
    lowlib=ct.CDLL('./prep.so')
    for f in ['newcontrol','releasec','runseq']:
        getattr(lowlib,f).argtypes=getattr(engine.lib,f).argtypes
        getattr(lowlib,f).restype=getattr(engine.lib,f).restype
    engine.lib=lowlib
    tables()
    jobs=[(s,d,'area') for d in (1,2) for s in read('graphs').s.tolist()]
    with Pool(5) as pool:
        a=sum(pool.map(run,jobs),[])
    y=pd.DataFrame(a,columns='s d model tail a q k Q norm'.split())
    y.model='prep'
    print(len(y),abs(y.norm-1).max())
    y.to_csv(D/'prep.csv',index=False)
    lock('prep',[D/'prep.csv'])
if __name__=='__main__':low()
