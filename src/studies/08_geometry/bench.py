from run import *
methods=['mid','match','c8','c6','grid','A','pair']
def timed(s,n,f):
    J,W,_=setup(s,0)
    h=np.array([params(s,5,k/4,1,4) for k in range(1,9)])
    records=[]
    for rep in range(4):
        for name in methods[rep:]+methods[:rep]:
            t=time.perf_counter()
            full=Bank(J,W)
            t1=time.perf_counter()
            bank=Bank(J,W,int(name[1])) if name.startswith('c') else full
            t2=time.perf_counter()
            if name in ['A','pair','grid']:
                ix={'A':[0,1],'pair':[0,6],'grid':range(8)}[name]
            else:
                y=bank.score(h,1 if name=='mid' else 2)[:,0]
                ix=np.argsort(-y,kind='stable')[:2]
            t3=time.perf_counter()
            value=max(full.score(h[ix],0)[:,0])
            t4=time.perf_counter()
            if rep:
                records.append(dict(s=s,n=n,f=f,rep=rep,method=name,blocks=len(bank.items),
                            setup_full=t1-t,setup_sub=t2-t1,proxy=t3-t2,exact=t4-t3,total=t4-t,Q=value))
            del bank,full
    return records
if __name__=='__main__':
    data=[]
    for g in read('graphs'):
        s,n,f=map(int,g.values())
        if s%100:continue
        data+=timed(s,n,f)
        print(s,len(data),flush=True)
    save('timings',data);lock('TIME',[D/'timings.csv'])
