from search import *
from pathlib import Path
import os
def extra():
    os.chdir('secondary')
    graphs=[];sites=[];edges=[];attempts=[]
    n,f=12,5
    for s in range(1252000,1260000):
        W,x,it=make(n,f,s);J=coupling(x);sep=J[W>0].min()-J[W==0].max()
        attempts.append(dict(s=s,n=n,f=f,it=it,sep=sep,keep=int(sep>0)))
        if sep<=0:continue
        for d in (0,1,2):
            y=x+.08*rng(s,4,d).normal(size=x.shape) if d else x
            m=y+.05*rng(s,5,d).normal(size=x.shape) if d else x
            for i,(real,obs) in enumerate(zip(y,m)):
                sites.append(dict(s=s,d=d,i=i,x=real[0],y=real[1],z=real[2],mx=obs[0],my=obs[1],mz=obs[2]))
        i,j=np.triu_indices(n,1);u=np.arange(1<<(n-1))[:,None]
        opt=((((u>>i)^(u>>j))&1)@W[i,j]).max()/W[i,j].sum()
        graphs.append(dict(s=s,n=n,f=f,opt=opt))
        for i,j in combinations(range(n),2):edges.append(dict(s=s,i=i,j=j,w=W[i,j],J=J[i,j]))
        if len(graphs)==32:break
    assert len(graphs)==32
    keys=['graphs','sites','edges','attempts']
    for k in keys:save(k,locals()[k])
    lock('input',[D/(k+'.csv') for k in keys])
    print('cubic draws',len(attempts),len(graphs),flush=True)
    tables();start=time.time();L=[]
    with Pool(7) as pool:
        for reg in regimes:
            for rows in pool.imap(run_search,[(s,reg) for s in read('graphs').s.tolist()]):L.extend(rows)
            print(reg,len(L),round(time.time()-start,2),flush=True)
        t=pd.DataFrame(L,columns='s regime q arm step g1 g2 g3 g4 g5 b1 b2 b3 b4 b5 Q norm'.split())
        t.to_csv(D/'search.csv',index=False)
        lock('trace',[D/'search.csv'])
        for name,group in [('nominal',[(0,'exact')]),('device',[(1,'area'),(2,'area')])]:
            jobs=[(s,d,model) for d,model in group for s in read('graphs').s.tolist()]
            rows=[]
            for t in pool.imap(run,jobs):rows.extend(t)
            out=pd.DataFrame(rows,columns='s d model tail a q k Q norm'.split())
            out.to_csv(D/(name+'.csv'),index=False)
            lock(name,[D/(name+'.csv')])
            print(name,len(rows),'max norm error',abs(out.norm-1).max(),flush=True)
if __name__=='__main__':
    for name in ['PLAN','engine','input','search','extension']:verify(name)
    extra()
