from engine import *
import sys,time
from multiprocessing import Pool
regimes={'ideal3':(3,0,'exact'),'ideal5':(5,0,'exact'),'device3':(3,1,'area')}
steps=[(100,24),(40,12),(16,6),(6,2)]
def hvec(z,q):
    p=len(z)//2
    return pack(np.array(z[:p])/1000,np.array(z[p:])/1000,q)
def seedvec(p,k):
    return (250*k,2250-250*k,*([250] if p==3 else [83,84,83]),150,*([210,210] if p==3 else [105]*4))
def propose(z,sector,step,seen,r,batch=4):
    p=len(z)//2
    lo=[1001 if sector=='L' else 250]+[50]*(p-1)+[100]*p
    hi=[1000 if sector=='S' else 2000]+[2500]*(p-1)+[570]*p
    candidates=[]
    # all elementary transfers in either direction, clipped at bounds.
    # Increase transfer length if a full poll around an unchanged point is exhausted.
    for mul in range(1,80):
        moves=[]
        for typ in range(2):
            for i,j in combinations(range(p*typ,p*(typ+1)),2):
                moves.append((typ,i,j))
        for index in r.permutation(len(moves)):
            typ,i,j=moves[index]
            for a,b in [(i,j),(j,i)]:
                t=min(mul*step[typ],z[a]-lo[a],hi[b]-z[b])
                if t<=0:continue
                h=list(z);h[a]-=t;h[b]+=t;h=tuple(h)
                if h not in seen and h not in candidates:candidates.append(h)
                if len(candidates)==batch:return candidates
    raise RuntimeError('no legal moves')
def run_search(job):
    s,reg=job
    p,d,model=regimes[reg]
    sim=Simulator(s,d,model)
    log=[]
    def record(q,arm,step,z,y):
        val,nm=y
        assert sum(z[:p])==2500 and sum(z[p:])==570 and min(z[1:p])>=50 and min(z[p:])>=100
        assert 250<=z[0]<=2000 and (arm[0]!='S' or z[0]<=1000) and (arm[0]!='L' or z[0]>1000)
        log.append((s,reg,q,arm,step,*z[:p],*([0]*(5-p)),*z[p:],*([0]*(5-p)),val,nm))
    for q in (0,1):
        scouts=[seedvec(p,k) for k in range(1,9)]
        scores=sim.eval([hvec(z,q) for z in scouts])
        for k,z in enumerate(scouts):record(q,'pilot',k+1,z,scores[k])
        # independent trajectories with shared deterministic ordering within graph, phase and depth
        for arm in ['S','L','U','S32','L32']:
            r=rng(s,6,p*10+q)
            seen=set(scouts);ids={'S':range(4),'L':range(4,8),'U':range(8)}[arm[0]]
            k=max(ids,key=lambda i:scores[i,0]);z=scouts[k];best=scores[k,0];i=0
            for scale in steps:
                for _ in range(2 if len(arm)>1 else 4):
                    cand=propose(z,arm[0],scale,seen,r)
                    seen.update(cand)
                    vals=sim.eval([hvec(v,q) for v in cand])
                    for u,y in zip(cand,vals):
                        i+=1;record(q,arm,i,u,y)
                        if y[0]>best:best=y[0];z=u
            assert len(seen)==8+i
    return log
if __name__=='__main__':
    for name in ['PLAN','engine','input','search']:verify(name)
    tables();start=time.time();L=[]
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 6) as pool:
        for reg in regimes:
            for rows in pool.imap(run_search,[(s,reg) for s in read('graphs').s.tolist()]):L.extend(rows)
            print(reg,len(L),round(time.time()-start,2),flush=True)
    t=pd.DataFrame(L,columns='s regime q arm step g1 g2 g3 g4 g5 b1 b2 b3 b4 b5 Q norm'.split())
    assert len(t)==60*3*(16+2*(64*3+32*2))
    t.to_csv(D/'search.csv',index=False)
    lock('trace',[D/'search.csv'])
