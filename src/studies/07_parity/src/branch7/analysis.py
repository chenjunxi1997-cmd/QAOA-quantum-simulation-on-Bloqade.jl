"""Audit locked grid, reselect two nominees, bootstrap only independent graphs."""
import csv,hashlib,itertools
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
D=Path('out_quantum_stage7')
for label in ['INPUT','FORECAST','GRID','NOISE']:
    for line in (D/(label+'.sha256')).read_text().splitlines():
        digest,path=line.split()
        assert hashlib.sha256((D/path).read_bytes()).hexdigest()==digest
import sys
if '--recomputed' not in sys.argv:
    assert hashlib.sha256((D/'forecast.csv').read_bytes()).hexdigest()=='6276c73ffa3d7bbc6a891fcdaa6eea2181c486e0a4afa8f8b3f210fe01e93de5'

def read(name):
    with (D/(name+'.csv')).open() as f:
        yield from csv.DictReader(f)

def save(name,rows):
    with (D/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def avg(rows,key):
    return float(np.mean([r[key] for r in rows]))

def pick(rows,**filters):
    return [r for r in rows if all(r[k]==v for k,v in filters.items())]

def gap(vals):
    return max(vals[:4])-max(vals[4:])

G={int(r['seed']):(int(r['n']),int(r['f'])) for r in read('graphs')}
ids=sorted(G)
assert sorted(Counter(G.values()).values())==[2,2,4,4,6,6]
timing={}
for t in read('times'):
    s,p,k=[int(t[x]) for x in ('seed','p','k')]
    a=[float(t['g'+str(j+1)]) for j in range(p)]
    b=[float(t['b'+str(j+1)]) for j in range(p)]
    total=.1+sum(a)+sum(b)
    assert a[0]==k/4 and abs(sum(b)-.57)<1e-10
    assert abs(total-(3.17 if t['mode']=='fixed' else 1.17+k/4))<1e-10
    timing[s,p,t['mode'],k]=total
assert len(timing)==768
traj=defaultdict(lambda:np.full((32,8),np.nan))
for r in read('noise'):
    s,j,q,p,k=map(int,(r[x] for x in ['seed','r','q','p','k']))
    key=s,0.,p,r['mode'],q
    a=traj[key]
    assert np.isnan(a[j-1,k-1])
    a[j-1,k-1]=float(r['Q'])
assert len(traj)==96 and all(np.all((v>=0)&(v<=1)) for v in traj.values())
data=defaultdict(dict)
for a,b in zip(read('forecast'),read('grid'),strict=True):
    assert list(a.values())[:8]==list(b.values())[:8]
    s,n,f,q,p,k=map(int,(a[x] for x in ['seed','n','f','q','p','k']))
    assert G[s]==(n,f)
    key=s,float(a['sigma']),p,a['mode'],q
    assert k not in data[key]
    data[key][k]=[float(t) for t in (b['Q'],a['mid'],a['match'])]
assert len(data)==816
choices={};byphase=[];curves=[]
for key,vals in sorted(data.items()):
    s,sig,p,m,q=key
    n,f=G[s]
    z=np.array([vals[k] for k in range(1,9)])
    assert np.all((z>=0)&(z<=1))
    # k=8 is identical for the two clocks.
    assert np.max(abs(z[-1]-data[s,sig,p,'cap',q][8]))<1e-11
    Q,mid,match=z.T
    i=int(Q.argmax())
    r=dict(seed=s,n=n,f=f,sigma=sig,p=p,mode=m,q=q,opt=i+1,Q=Q[i],G=gap(Q))
    for model,y in [('mid',mid),('match',match),('fixed2',None)]:
        picks=np.argsort(-y,kind='stable')[:2] if y is not None else np.array([0,6])
        j=min(picks,key=lambda j:(-Q[j],j))
        if y is not None:
            err=abs(y-Q)
            r[model+'_G']=gap(y)
            r[model+'_MAE']=err.mean()
            r[model+'_maxerr']=max(err)
            r[model+'_direct']=Q[i]-Q[picks[0]]
            r[model+'_sign']=int((gap(y)>=0)==(gap(Q)>=0))
            r[model+'_postcheck']=int(abs(gap(y))>2*max(err))
            if r[model+'_postcheck']:
                assert r[model+'_sign']
        r[model+'_k']=j+1
        r[model+'_Q']=Q[j]
        r[model+'_T']=timing[s,p,m,j+1]
        r[model+'_loss']=Q[i]-Q[j]
    if key in traj:
        v=traj[key].mean(axis=0)
        r['noise_G']=gap(v)
        r['noise_upper']=max(v)
        for tag in ['match','mid','fixed2']:
            r[tag+'_noise']=v[r[tag+'_k']-1]
        r['nominal_best_noise']=v[i]
    choices[key]=r
    byphase.append(r)
    for k in range(8):
        curves.append(dict(seed=s,n=n,f=f,sigma=sig,p=p,mode=m,q=q,k=k+1,T=timing[s,p,m,k+1],Q=Q[k],mid=mid[k],match=match[k],noise=traj[key][:,k].mean() if key in traj else ''))
save('curves',curves)
save('selection',[{k:v for k,v in r.items() if 'noise' not in k} for r in byphase])
noisy=[r for r in byphase if 'noise_G' in r]
save('replay',noisy)
pairs=[]
for (s,sig,p,m,q),r in choices.items():
    if q!=0:
        continue
    z=choices[s,sig,p,m,4]
    t={k:r[k] for k in ['seed','n','f','sigma','p','mode']}
    t.update(g0=r['G'],gpi=z['G'],contrast=r['G']-z['G'],even=(r['G']+z['G'])/2,odd=(r['G']-z['G'])/2)
    for name in ['','match_','mid_','noise_']:
        if name+'G' not in r:
            continue
        a,b=r[name+'G'],z[name+'G']
        t[name+'flip']=int((a>=0)!=(b>=0))
        t[name+'forward']=int(a>=0 and b<0)
        if name:
            t[name+'correct']=int(t[name+'flip']==t['flip'])
            t[name+'direction']=int((a>=0)==(t['g0']>=0) and (b>=0)==(t['gpi']>=0))
    pairs.append(t)
save('pairs',[{k:v for k,v in r.items() if not k.startswith('noise_')} for r in pairs])
save('noise_pairs',[r for r in pairs if 'noise_flip' in r])
pr=pick(pairs,sigma=0.)
sel=[r for r in byphase if r['sigma']==0 and r['q'] in (0,4)]
assert len(pr)==96 and len(sel)==192
graphrows=[]
for s in ids:
    ss=pick(sel,seed=s)
    ps=pick(pr,seed=s)
    a=dict(seed=s,n=G[s][0],f=G[s][1],H1=avg(pick(ps,mode='cap'),'contrast'),freq=avg(ps,'flip'),
           accuracy=avg(ps,'match_correct'),H3=avg(ss,'match_Q')-avg(ss,'mid_Q'))
    graphrows.append(a)
save('pergraph',graphrows)
rng=np.random.default_rng(571229)
ix=np.hstack([rng.choice(v,size=(20000,len(v))) for key in sorted(set(G.values())) for v in [[i for i,s in enumerate(ids) if G[s]==key]]])
def estimate(index):
    def av(k):
        return np.array([a[k] for a in graphrows])[index].mean(axis=-1)
    return [av('H1'),av('accuracy')-np.maximum(av('freq'),1-av('freq')),av('H3')]
tests=[]
for j,(v,draw) in enumerate(zip(estimate(np.arange(24)),estimate(ix))):
    lo,hi=np.quantile(draw,[.05/6,1-.05/6])
    gate=j!=0 or min(avg(pick(pr,mode='cap',p=p),'contrast') for p in (3,5))>0
    tests.append(dict(test='H'+str(j+1),mean=v,lo=lo,hi=hi,passed=int(lo>0 and gate)))
    print('H',j+1,*(round(float(x),9) for x in (v,lo,hi)),gate)
save('tests',tests)
def fmt(*v):
    return ' '.join(f'{x:.7f}' for x in v)
def count(rows,k):
    return sum(int(r[k]) for r in rows)
for lab,group in [('all',pr)]+[(m+str(p),pick(pr,mode=m,p=p)) for m in ['cap','fixed'] for p in (3,5)]+[(str(k),pick(pr,n=k)) for k in [12,16,18]]+[(str(f),pick(pr,f=f)) for f in (1,2)]:
    print('pairs',lab,len(group),'short0 pi',sum(r['g0']>=0 for r in group),sum(r['gpi']>=0 for r in group),'flip forward hit direction mid',*(count(group,k) for k in ['flip','forward','match_correct','match_direction','mid_correct']),'G0 Gpi diff',fmt(*(avg(group,k) for k in ['g0','gpi','contrast'])))
for tag in ('match','mid'):
    cm=Counter((r['flip'],r[tag+'_flip']) for r in pr)
    print(tag,cm,'BA',fmt(np.mean([avg(pick(pr,flip=i),tag+'_correct') for i in [0,1]])))
    print('mae immediate regret signs postcheck',fmt(avg(sel,tag+'_MAE'),avg(sel,tag+'_direct')),count(sel,tag+'_sign'),count(sel,tag+'_postcheck'))
for tag in ['match','mid','fixed2']:
    print('sel',tag,'Q loss T exact hits noise',fmt(*(avg(sel,tag+k) for k in ['_Q','_loss','_T'])),sum(r[tag+'_loss']<1e-10 for r in sel),fmt(avg(noisy,tag+'_noise')))
print('oracle',fmt(avg(sel,'Q'),avg(noisy,'Q'),avg(noisy,'nominal_best_noise'),avg(noisy,'noise_upper')))
print('match-mid win tie loss',Counter(np.sign(round(r['match_Q']-r['mid_Q'],10)).item() for r in sel))
print('uncertain',[(tol,sum(min(abs(r['g0']),abs(r['gpi']))>tol and r['flip'] for r in pr)) for tol in (0,.001,.005,.01)])
phase=[]
for sig,m,p,q in itertools.product((0.,.08,.16),('cap','fixed'),(3,5),range(5)):
    group=pick(byphase,n=12,sigma=sig,mode=m,p=p,q=q)
    phase.append(dict(sigma=sig,mode=m,p=p,q=q,deg=q*45,G=avg(group,'G'),match=avg(group,'match_G'),mid=avg(group,'mid_G'),short=sum(r['G']>=0 for r in group)))
save('phase',phase)
for m,p in itertools.product(('cap','fixed'),(3,5)):
    t=pick(phase,mode=m,p=p,sigma=0.)
    print('phase',m,p,fmt(*(r['G'] for r in t)),[r['short'] for r in t])
    y=pick(noisy,mode=m,p=p)
    a=pick(pairs,mode=m,p=p,n=12,sigma=0.)
    print('noise',m,p,'flip original noise agree nominal-match predicts noise',count(a,'flip'),count(a,'noise_flip'),count(a,'noise_correct'),sum(r['match_flip']==r['noise_flip'] for r in a),'mean noisy contrasts',fmt(avg(pick(y,q=0),'noise_G'),avg(pick(y,q=4),'noise_G')))
for sig in (0.,.08,.16):
    t=pick(pairs,n=12,sigma=sig)
    a=pick(pairs,n=12,sigma=0.)
    print('geom',sig,'flip match-hit preserved',count(t,'flip'),count(t,'match_correct'),sum(x['flip']==y['flip'] for x,y in zip(a,t,strict=True)))
a=pick(pairs,n=12,sigma=0.)
print('nominal vs noisy',Counter((t['flip'],t['noise_flip']) for t in a),'match vs noisy',Counter((t['match_flip'],t['noise_flip']) for t in a))
print('noise pair instability split 16')
for slab in [slice(0,16),slice(16,32)]:
    print(Counter((t['noise_flip'],int((gap(traj[t['seed'],0.,t['p'],t['mode'],0][slab].mean(axis=0))>=0)!=(gap(traj[t['seed'],0.,t['p'],t['mode'],4][slab].mean(axis=0))>=0))) for t in a))
print('primary interaction by depth and family')
for p in (3,5):
    for f in [1,2,None]:
        sub=[r for r in pr if r['p']==p and (f is None or r['f']==f)]
        print(p,f,fmt(*(avg(pick(sub,mode=m),'contrast') for m in ['cap','fixed'])))
print('nominal selection use time per mode')
for m in ('cap','fixed'):
    print(m,[round(avg(pick(sel,mode=m),tag+k),7) for tag in ('match','mid','fixed2') for k in ('_Q','_T')])
