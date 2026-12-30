from prepare import *
from scipy.stats import chi2
dll=ct.CDLL('./split.so')
dll.go.argtypes=args+[ct.c_int];dll.go.restype=ct.c_double
def filepred(s):
    return D/f'pred_{s}.npz'
def split(x,j,w,l):
    a=coupling(x);off=2*(j-a).sum(1)
    y=np.zeros((8,8))
    dr=dll.go(len(j),a.ctypes.data,w.ctypes.data,off.ctypes.data,y.ctypes.data,l)
    assert dr<1e-10 and np.isfinite(y).all()
    return y,dr
def nlist(n):return sorted({n//4,n//2,n*3//4,n,n//4 if n==12 else 2})
def flag(s,n,r):
    return int((1<<rng(s,13,r).permutation(n)[:n//2]).sum())
def variants(s,r):
    v=tables()[2].loc[s]; n=int(v.n);sels=masks(s)
    m=sels['Strength'][n//2]
    items={'main':(int(m),'base')}
    if v.panel=='M':
        items={'main':(int(sels['Risk'][n//2]),'base')}
        for k in nlist(n):
            if k!=n//2:items['k%d'%k]=(int(sels['Risk'][k]),'base')
        for key in ['Score','Strength']:
            items[key]=(int(sels[key][n//2]),'base')
        items['Random']=(flag(s,n,r),'base')
    if v.panel=='S':
        items.update(rawshift=(int(m),'shift'),corrected=(int(m),'adjust'))
    return items
def work(s):
    v=tables()[2].loc[s];n=int(v.n)
    x,j,w=layout(s)
    times=[];rec={};ids={}
    dr=0.
    def calc(d,l,r,key):
        nonlocal dr
        t=time.process_time()
        y,e=split(x+d,j,w,l)
        cost=time.process_time()-t; dr=max(dr,e)
        times.append([r,key,l,cost])
        return y
    def series(d,r,key):
        out=[None]*3
        for a in rng(s,77,r+1).permutation(3):
            out[a]=calc(d,int(a+1),r,key)
        return np.stack(out)
    base=series(0,-1,'base')
    for r in range(int(v.draws)):
        cache={}
        for key,(mask,mode) in variants(s,r).items():
            if (mask,mode) not in cache:
                d=measured(s,mask,r,mode)
                if key=='main':
                    a=series(d,r,key)
                    rec.setdefault('series',[]).append(a)
                    cache[(mask,mode)]=(4*a[1]-a[0])/3
                else:
                    cache[(mask,mode)]=(4*calc(d,2,r,key)-calc(d,1,r,key))/3
            rec.setdefault(key,[]).append(cache[(mask,mode)])
            ids.setdefault('mask_'+key,[]).append(mask)
    np.savez(filepred(s),**rec,**ids,base=base,dr=dr,tm=np.array(times,dtype='U40'))
    print(s,n,round(sum(q[-1] for q in times),3),dr,flush=True)
if __name__=='__main__':
    group=sys.argv[1]
    for f in ['PLAN','input','prep','split','masks'+group]:verify(f)
    ids=panel(group)
    with Pool(int(sys.argv[2])) as pool:
        pool.map(work,ids,chunksize=1)
    lock('pred'+group,[filepred(s) for s in ids])

