from predict import *
from prepare import *
def main():
    for k in ['PLAN','input','prep','direct','split','masksM','predM','exactM','benchmark']:verify(k)
    cases=read('graphs').query("panel=='M' and rep==0")
    stats=[]
    for v in cases.itertuples():
        s=v.s;x,j,w=layout(s);n=v.n
        t=masks(s);q,g=nominal(s)
        pr=dict(np.load(filepred(s)))
        d=measured(s,t['Risk'][n//2],0)
        z=dict(np.load(D/f'exact_{s}.npz'))
        a0=pr['base'];x0=x+d
        def AE():
            return q+((4*split(x0,j,w,2)[0]-split(x0,j,w,1)[0])-(4*a0[1]-a0[0]))/3
        def AS3():return q+split(x0,j,w,3)[0]-a0[2]
        def Plug():return ref(x0,j,w)[0]
        def Linear():return q+np.einsum('hkid,id->hk',g,d)
        for rep in range(3):
            for f in rng(s,89,rep).permutation([Plug,Linear,AE,AS3]):
                start=time.process_time_ns()
                runs=1000 if f is Linear else 1
                for _ in range(runs):
                    val=f();idx=val.argmax(1)
                elapsed=(time.process_time_ns()-start)*1e-9/runs
                desired={Plug:z['plug'][0],AE:q+pr['main'][0]-(4*a0[1]-a0[0])/3,AS3:q+pr['series'][0,2]-a0[2],Linear:Linear()}
                assert abs(val-desired[f]).max()<1e-10
                stats.append((s,n,v.f,rep,f.__name__,runs,elapsed))
        print(s,'done',flush=True)
    write(pd.DataFrame(stats,columns='s n f rep method repeats seconds'.split()),'benchmark',D)
    lock('benchout',[D/'benchmark.csv'])
if __name__=='__main__':main()
