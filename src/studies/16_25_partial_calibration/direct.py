from prepare import *
def score(x,j,w,s=None,r=None):
    if s is None:return ref(x,j,w)
    a=coupling(x);dd=.05*rng(s,32,r).normal(size=len(x))
    off=2*(j-a).sum(1)+dd
    g=1+.01*rng(s,33,r).normal()
    y=np.zeros((8,8))
    dll=ct.CDLL('./stress.so')
    dll.joint.argtypes=args+[ct.c_double];dll.joint.restype=ct.c_double
    dr=dll.joint(len(j),a.ctypes.data,w.ctypes.data,off.ctypes.data,y.ctypes.data,g)
    assert dr<1e-10
    return y,dr
def tablefile(s):return D/f'exact_{s}.npz'
def direct(s):
    x,j,w=layout(s);n=len(j)
    group=tables()[2].loc[s].panel
    m=int(masks(s)['Risk' if group=='M' else 'Strength'][n//2])
    tm=[];dr=0.
    def run(v,tag,rep=-1):
        nonlocal dr
        t=time.process_time()
        a,z=score(x+v,j,w,s if tag=='joint' else None,rep)
        tm.append([rep,dict(nom=0,plug=1,gold=2,twin=3,joint=4,plus=5,minus=6,p2=7,m2=8)[tag],time.process_time()-t])
        dr=max(dr,z);return a
    z=run(0,'nom')
    if group=='M':assert abs(z-nominal(s)[0]).max()<1e-10
    print(s,n,'nominal seconds',round(tm[-1][-1],4),flush=True)
    rows=[]
    for r in range(int(tables()[2].loc[s].draws)):
        d=measured(s,m,r)
        row={'plug':run(d,'plug',r)}
        if group=='M':
            h=1/16
            row.update(plus=run(h*d,'plus',r),minus=run(-h*d,'minus',r))
            if r==0:
                row.update(p2=run(h*d/2,'p2',r),m2=run(-h*d/2,'m2',r))
            t=.08*rng(s,26,r).normal(size=x.shape)
            t[((m>>np.arange(n))&1)==1]/=np.sqrt(17)
            row['twin']=run(d+t,'twin',r)
        actual=.08*rng(s,3,r).normal(size=x.shape)
        row['gold']=run(actual,'gold',r)
        if group=='S':row['joint']=run(actual,'joint',r)
        rows.append(row)
        if n>=14:print(s,'field',r,round(sum(i[2] for i in tm),3),flush=True)
    v={k:np.stack([b[k] for b in rows if k in b]) for k in rows[0]}
    np.savez(tablefile(s),**v,Q0=z,tm=tm,dr=dr,mask=m)
    print(s,n,'done',round(sum(i[2] for i in tm),2),dr,flush=True)
if __name__=='__main__':
    group=sys.argv[1]
    for f in ['PLAN','input','prep','direct','masks'+group]:verify(f)
    ids=panel(group)
    with Pool(int(sys.argv[2])) as pool:
        pool.map(direct,ids,chunksize=1)
    lock('exact'+group,[tablefile(s) for s in ids])

