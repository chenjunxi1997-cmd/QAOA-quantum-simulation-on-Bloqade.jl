from policies import *
from engine import gradients,ref
def fresh(task):
    panel,n,f,m=task;batch=[];tries=[]
    for z in range(10000):
        s=152000000+n*100000+10000*f+z
        W,x,it=make(n,f,s)
        sep=None
        if it!=-1:
            J=coupling(x);sep=J[W>0].min()-J[W==0].max()
        valid=it!=-1 and sep>0
        tries.append(dict(panel=panel,s=s,n=n,f=f,it=it,sep=sep,keep=int(valid)))
        if valid:batch.append((panel,s,n,f,W,x))
        if len(batch)==m:break
    assert len(batch)==m
    print(panel,n,f,len(tries),flush=True)
    return tries,batch
def verify_first():
    from os import chdir
    chdir('..')
    for f in ['PLAN','engine','policy','extension']:verify(f)
    chdir('holdout')
if __name__=='__main__':
    from multiprocessing import Pool
    verify_first();D.mkdir(exist_ok=True)
    tasks=[(p,n,f,m) for p,n,m in [('H',10,5),('H',12,5)] for f in range(1,6)]
    graphs=[];sites=[];edges=[];attempts=[]
    with Pool(5) as pool:
        for t,b in pool.map(fresh,tasks):
            attempts.extend(t)
            for rep,(panel,s,n,f,W,x) in enumerate(b):
                J=coupling(x)
                for i,(a,bb,c) in enumerate(x):
                    sites.append(dict(s=s,i=i,x=a,y=bb,z=c))
                graphs.append(dict(panel=panel,s=s,n=n,f=f,rep=rep,draws=8))
                for i,j in combinations(range(n),2):edges.append(dict(s=s,i=i,j=j,w=W[i,j],J=J[i,j]))
    assert len(set(q['s'] for q in graphs))==50
    keys=['graphs','sites','edges','attempts']
    for k in keys:save(k,locals()[k])
    lock('input',[D/(k+'.csv') for k in keys])

    with Pool(7) as pool:
        r=pool.map(gradients,[g['s'] for g in sorted(graphs,key=lambda x:-x['n'])],chunksize=1)
    write(pd.DataFrame(r,columns='s n cpu nominal_err norm_err trans torque phase fd'.split()),'nominal',D)
    lock('nominal',[D/'nominal.csv']+[rootfile(s) for s in sorted([g['s'] for g in graphs])])
    z=[design(g['s']) for g in graphs]
    write(pd.DataFrame(sum([v[0] for v in z],[]),columns='s n tau k method mask model lower'.split()),'designs',D)
    lock('selection',[D/'designs.csv'])
    print('supplementary designs locked')
