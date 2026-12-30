"""Exploratory only: denser axes and interpolation between the two time policies."""
from analysis import D,read,save,np,hashlib,defaultdict,Counter,pick,avg,data,pr
d,path=(D/'REFINED.sha256').read_text().split()
assert hashlib.sha256((D/path).read_bytes()).hexdigest()==d
group=defaultdict(list)
check=0
for r in read('refined'):
    s,f,p,j,q,k=[int(r[t]) for t in ('seed','f','p','j','q','k')]
    x=k/16
    assert abs(float(r['T'])-(1.17+x+j/4*(2-x)))<1e-10
    v=np.array([float(r[t]) for t in ('Q','mid','match')])
    if j in (0,4) and q%4==0 and k%4==0:
        ref=data[s,0.,p,'cap' if j==0 else 'fixed',q//4][k//4]
        assert max(abs(v-ref))<1e-10
        check+=1
    group[s,f,p,j,q].append((k,v))
assert check==1920 and len(group)==960
fine=[]
for (s,f,p,j,q),rows in sorted(group.items()):
    assert [r[0] for r in rows]==list(range(4,33))
    v=np.array([r[1] for r in rows])
    gaps=v[:13].max(axis=0)-v[13:].max(axis=0)
    out=dict(seed=s,f=f,p=p,j=j,q=q,G=gaps[0],mid=gaps[1],match=gaps[2],x=(v[:,0].argmax()+4)/16)
    for i,tag in [(1,'mid'),(2,'match')]:
        out[tag+'_loss']=v[:,0].max()-max(v[np.argsort(-v[:,i],kind='stable')[:2],0])
    fine.append(out)
save('fine_decisions',fine)
end=[]
for r in pick(fine,q=0):
    t,=pick(fine,seed=r['seed'],p=r['p'],j=r['j'],q=16)
    d=dict(seed=r['seed'],f=r['f'],p=r['p'],j=r['j'],g0=r['G'],gpi=t['G'],variation=r['G']-t['G'])
    for k in ('G','match','mid'):
        d[k+'_flip']=int((r[k]>=0)!=(t[k]>=0))
        d[k+'_correct']=int(d[k+'_flip']==d['G_flip'])
    end.append(d)
save('fine_pairs',end)
print('fine checked',check)
for p in (3,5):
    for j in range(5):
        a=pick(end,j=j,p=p)
        print('budget',p,j,round(avg(a,'variation'),6),sum(t['G_flip'] for t in a))
a=[t for t in end if t['j'] in (0,4)]
print('fine endpoints',sum(t['G_flip'] for t in a),sum(t['match_correct'] for t in a),sum(t['mid_correct'] for t in a))
print('coarse->fine',Counter((pick(pr,seed=t['seed'],p=t['p'],mode='cap' if t['j']==0 else 'fixed')[0]['flip'],t['G_flip']) for t in a))
t=[r for r in fine if r['j'] in (0,4)]
print('fine phase',len(t))
for tag in ['mid','match']:
    print(tag,'sign hit',sum((z['G']>=0)==(z[tag]>=0) for z in t),'average loss',avg(t,tag+'_loss'),'hits',sum(z[tag+'_loss']<1e-10 for z in t))
for p in (3,5):
    for j in (0,4):
        changes=[]
        for r in pick(a,p=p,j=j):
            z=pick(t,seed=r['seed'],p=p,j=j)
            changes.append(int(np.count_nonzero(np.diff([w['G']>=0 for w in z]))))
        print('phase sign changes',p,j,Counter(changes))
for p in (3,5):
    heat=[]
    for q in range(17):
        r=dict(deg=q*180/16)
        for j in (0,4):
            for f in (1,2):
                v=pick(t,p=p,j=j,q=q,f=f)
                r[f'j{j}f{f}']=avg(v,'G')
            r['g'+str(j)]=avg(pick(t,p=p,j=j,q=q),'G')
        heat.append(r)
    save('figure'+str(p),heat)
