"""Run from the root, never pool multiple measurements as independent graphs."""
import csv, hashlib, itertools
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
D=Path('out_quantum_stage6')
for stage in 'INPUT FORECAST GRID SEARCH EXTRA SUFFIX START CONTROL'.split():
    for line in (D/(stage+'.sha256')).read_text().splitlines():
        sha,name=line.split()
        assert hashlib.sha256((D/name).read_bytes()).hexdigest()==sha

def read(name):
    with (D/(name+'.csv')).open() as f:
        yield from csv.DictReader(f)

def save(name,rows):
    with (D/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def avg(vals):
    return float(np.mean(list(vals)))

def val(r,key='Q'):
    return float(r[key])

def fmt(*v):
    return ' '.join(f'{x:.8f}' for x in v)

graphs={r['seed']:(r['n'],r['f'],val(r,'s')) for r in read('graphs')}
ids=sorted(graphs,key=lambda s:(graphs[s],s))
assert list(Counter(graphs[s][:2] for s in ids).values())==[4]*6
print('Attempts',Counter(r['status'] for r in read('attempts')))
# Identical bootstrap draws for each of the four contrasts.
idx=(np.random.default_rng(461229).integers(4,size=(10000,6,4))+4*np.arange(6)[None,:,None]).reshape(-1,24)
tests=[]
pergraph={s:dict(seed=s,n=n,f=f,s=k) for s,(n,f,k) in graphs.items()}
def test(tag,by,gate=True):
    a=np.array([avg(by[s]) for s in ids])
    for s,x in zip(ids,a):
        pergraph[s][tag]=x
    lo,hi=np.quantile(a[idx].mean(axis=1),[.00625,.99375])
    print(tag,fmt(a.mean(),lo,hi),'positive',sum(a>1e-10),'range',fmt(a.min(),a.max()),'other gate',gate)
    tests.append(dict(test=tag,mean=a.mean(),lo=lo,hi=hi,positive=sum(a>1e-10),passed=int(lo>0 and gate)))

def key(r):
    return tuple(r[x] for x in ('seed','p','mode','method','arm'))

def outside(r):
    return max(val(r,'g'+str(j+1)) for j in range(int(r['p'])))*graphs[r['seed']][2]>1+1e-10

best={};start={};counts=Counter();pool=defaultdict(list)
for filename in ('trace','sensitivity'):
    extra=filename=='sensitivity'
    for r in read(filename):
        s,p,mode,method,arm=key(r)
        n,f,k=graphs[s]
        assert n==r['n'] and f==r['f'] and 0<=val(r)<=1
        limit=float(r.get('limit',3.2))
        t=.1
        for j in range(1,int(p)+1):
            x,y=val(r,'g'+str(j)),val(r,'b'+str(j))
            assert .025-1e-10<=y<=.215+1e-10 and x>=.04-1e-10
            if arm=='B' and j==1:
                assert 1.35-1e-10<=x*k<=1.95+1e-10
            elif arm!='U':
                assert x*k<=1+1e-10
            t+=x+y
        assert abs(t-val(r,'T'))<1e-10 and t<=limit+1e-10 and (mode=='cap' or abs(t-limit)<1e-10)
        h=(s,p,mode,method,arm,limit,extra)
        counts[h]+=1
        assert int(r['eval'])==counts[h]
        if h not in start:
            start[h]=r
        if h not in best or val(r)>val(best[h]):
            best[h]=r
        if not extra:
            pool[s,p,method,arm].append(r)
assert len(counts)==864+1152 and set(counts.values())=={64}
front=[]
for group,rows in pool.items():
    assert len(rows)==128
    high=-1
    for r in sorted(rows,key=lambda r:(round(val(r,'T'),10),-val(r))):
        if val(r)>high+1e-10:
            front.append(r)
            high=val(r)
save('pareto',front)
print('empirical fronts',len(pool),len(front))
hw={key(r):r for r in read('hardware')}
assert len(hw)==864
for h,r in hw.items():
    w=best[h+(3.2,False)]
    assert all(r[k]==w[k] for k in list(r)[:10])
    assert val(r,'Treal')<=3.2 and abs(val(r,'Treal')-val(r,'T'))<=.00050001
    assert (r['method']=='FD')==bool(r['fine']) and (r['n']=='10')==bool(r['band'])
    assert (r['method']=='FD' and r['n']=='10')==bool(r['twice'])
    assert val(r,'peak')<=15.8 and val(r,'dmin')>=5 and val(r,'detuning')<=125
for k in ('Treal','dmin','detuning','span','peak','areaerr','sep'):
    v=[val(r,k) for r in hw.values()]
    print(k,min(v),max(v))
for k,j in [('fine','compiled'),('twice','band')]:
    v=[abs(val(r,k)-val(r,j)) for r in hw.values() if r[k]]
    print(k,len(v),max(v))
    assert max(v)<5e-7
gs=list(itertools.product(ids,'35',('FD','NM','GP')))
def series(mode,arm,metric='Q',subset=gs):
    return np.array([val(hw[s,p,mode,m,arm],metric) for s,p,m in subset])
for mode in ('cap','fixed'):
    for tag,a,b,k in [('H1','A','B','Q'),('H2','A','U','Q'),('H3','A','B','compiled')]:
        diff=series(mode,a,k)-series(mode,b,k)
        by=defaultdict(list)
        for (s,p,m),x in zip(gs,diff):
            by[s].append(x)
        mm=diff.reshape(-1,3).mean(axis=0)
        if mode=='cap':
            test(tag,by,tag!='H1' or min(mm)>0)
        print(mode,tag,'FD NM GP',fmt(*mm),'win tie loss',sum(diff>1e-10),sum(abs(diff)<=1e-10),sum(diff< -1e-10))
    for arm in 'ABU':
        sel=[(s,p,mode,m,arm,3.2,False) for s,p,m in gs]
        print(mode,arm,'start',fmt(avg(val(start[h]) for h in sel)),'outside',sum(outside(best[h]) for h in sel))
    for p0 in ('3','5','35'):
        ss=[g for g in gs if g[1] in p0]
        print(mode,p0,'Q T compiled per A B U',fmt(*(series(mode,a,k,ss).mean() for a in 'ABU' for k in ('Q','T','compiled'))))
    sub=[g for g in gs if graphs[g[0]][0]=='10']
    print(mode,'n10 compiled band',fmt(*(series(mode,a,k,sub).mean() for a in 'ABU' for k in ('compiled','band'))))
    print(mode,'starts A U identical',sum(start[s,p,mode,m,'A',3.2,False]=={**start[s,p,mode,m,'U',3.2,False],'arm':'A'} for s,p,m in gs))
    for n in ('10','12','14'):
        for f in '12':
            subset=[g for g in gs if graphs[g[0]][:2]==(n,f)]
            print(mode,n,f,'AB',fmt(*((series(mode,'A',k,subset)-series(mode,'B',k,subset)).mean() for k in ('Q','compiled'))))
print('cap minus fixed for A B U',fmt(*(np.mean(series('cap',a)-series('fixed',a)) for a in 'ABU')))
sweep=[]
for mode,lim in [('cap',2.4),('cap',2.8),('cap',3.2),('fixed',3.2)]:
    z=[]
    for arm in 'ABU':
        keys=[(s,p,mode,m,arm,lim,arm=='B' or lim!=3.2) for s,p,m in gs]
        q=np.array([val(best[k]) for k in keys])
        z.append(q)
        sweep.append(dict(mode=mode,limit=lim,arm=arm,Q=q.mean(),T=avg(val(best[k],'T') for k in keys),start=avg(val(start[k]) for k in keys)))
    print('shared tail before projection',mode,lim,'ABU',fmt(*(q.mean() for q in z)),'AB graph wins',sum((z[0]-z[1]).reshape(24,-1).mean(axis=1)>0))
save('sweep',sweep)
pred=defaultdict(list)
for a,b in zip(read('forecast'),read('grid'),strict=True):
    assert list(a.values())[:5]==list(b.values())[:5]
    pred[a['seed'],a['layer']].append({**a,**b})
assert len(pred)==120
by=defaultdict(list);decisions=[]
for (s,l),rows in pred.items():
    assert [int(r['k']) for r in rows]==list(range(1,41))
    q=np.array([val(r) for r in rows])
    j=q.argmax()
    true=q>=q[j]-.005
    r=dict(seed=s,layer=l,opt=j+1,Q=q[j],size=int(true.sum()),gap=q[:20].max()-q[20:].max())
    for method in ('base','single','mid','match'):
        if method=='base':
            k=int(rows[0]['base'])-1
        else:
            y=np.array([val(t,method) for t in rows])
            k=y.argmax()
            keep=y>=y[k]-.005
            r[method+'_mae']=np.mean(abs(y-q))
            r[method+'_count']=int(keep.sum())
            r[method+'_coverage']=int(keep[j])
            r[method+'_purity']=true[keep].mean()
        r[method+'_pick']=k+1
        r[method+'_correct']=int((k<20)==(j<20))
        r[method+'_loss']=q[j]-q[k]
        r[method+'_hit']=int(true[k])
    by[s].append(r['mid_loss']-r['match_loss'])
    decisions.append(r)
test('H4',by)
print('short wins',sum(t['opt']<=20 for t in decisions),'mean true set',avg(r['size'] for r in decisions))
for method in ('base','single','mid','match'):
    print(method,{k:round(avg(r[k] for r in decisions),7) for k in decisions[0] if k.startswith(method+'_')})
for l in '12345':
    d=[r for r in decisions if r['layer']==l]
    print('layer',l,'short',sum(t['opt']<=20 for t in d),'optimal k',min(t['opt'] for t in d),max(t['opt'] for t in d),'mid match base',fmt(*(avg(t[m+'_loss'] for t in d) for m in ['mid','match','base'])))
print('equal picks',sum(r['match_pick']==r['mid_pick'] for r in decisions))
save('contrasts',[pergraph[s] for s in ids])
save('tests',tests)
for mode in ('cap','fixed'):
    print(mode,'starts within 1e-10',sum(abs(val(start[s,p,mode,m,'A',3.2,False])-val(start[s,p,mode,m,'U',3.2,False]))<1e-10 for s,p,m in gs))
    for p0 in '35':
        sub=[g for g in gs if g[1]==p0]
        print(mode,p0,'U outside',sum(outside(best[s,p,mode,m,'U',3.2,False]) for s,p,m in sub),
              'A>B graph count',sum((series(mode,'A',subset=sub)-series(mode,'B',subset=sub)).reshape(24,3).mean(axis=1)>0))
# Post hoc comparisons; do not combine these calls with the primary budget.
suffix=defaultdict(list)
for t,b,a in zip(read('continuation'),read('grid'),read('forecast'),strict=True):
    assert [t[k] for k in ('seed','layer','k')]==[b[k] for k in ('seed','layer','k')]
    if t['layer']=='5':
        assert max(abs(val(t,k)-val(b if k=='Q' else a,k)) for k in ('Q','mid','match'))<1e-10
    suffix[t['seed'],t['layer']].append(t)
for r in decisions:
    rows=suffix[r['seed'],r['layer']]
    assert len(rows)==40
    q=np.array([val(t) for t in rows])
    j=q.argmax()
    r['end_opt']=j+1
    r['end_T']=val(rows[j],'T')
    r['end_gap']=q[:20].max()-q[20:].max()
    for m in ['mid','match','opt','base']:
        k=np.argmax([val(t,m) for t in rows]) if m in ('mid','match') else r[m if m=='opt' else 'base_pick']-1
        r['end_'+m+'_loss']=q[j]-q[k]
        r['end_'+m+'_hit']=int(q[j]-q[k]<=.005)
        r['end_'+m+'_short']=int(k<20)
print('immediate -> terminal',Counter((t['opt']<=20,t['end_opt']<=20) for t in decisions))
print('end T>3.2',sum(t['end_T']>3.2 for t in decisions))
for m in ['mid','match','opt','base']:
    print('end',m,avg(t['end_'+m+'_loss'] for t in decisions),sum(t['end_'+m+'_hit'] for t in decisions),sum(t['end_'+m+'_short'] for t in decisions))
for l in '12345':
    d=[t for t in decisions if t['layer']==l]
    print('end layer',l,'short',sum(t['end_opt']<=20 for t in d),'mean end gap, immediate loss',fmt(avg(t['end_gap'] for t in d),avg(t['end_opt_loss'] for t in d)))
print('long first immediate',avg(t['end_opt_loss'] for t in decisions if t['layer']=='1' and t['opt']>20))
save('decisions',decisions)
ss=defaultdict(list)
for r in read('start'):
    assert r['arm']=='U'
    ss[key(r)].append(r)
    h=ss[key(r)]
    assert int(r['eval'])==len(h)
    assert val(r,'T')<=3.2+1e-10 and (r['mode']=='cap' or abs(val(r,'T')-3.2)<1e-10)
    if len(h)==1:
        s,p,mode,m,_=key(r)
        a=start[s,p,mode,m,'A',3.2,False]
        for tag in ('g','b'):
            fields=[tag+str(i+1) for i in range(int(p))]
            target=avg(val(a,k) for k in fields)
            assert all(abs(val(r,k)-(target if mode=='cap' else val(a,k)))<1e-10 for k in fields)
assert len(ss)==288 and all(len(h)==64 for h in ss.values())
for mode in ('cap','fixed'):
    for p0 in ('3','5','35'):
        subset=[g for g in gs if g[1] in p0]
        x=[ss[s,p,mode,m,'U'] for s,p,m in subset]
        orig=series(mode,'U' if mode=='cap' else 'A',subset=subset)
        prime=np.array([max(map(val,t)) for t in x])
        print('start',mode,p0,'first best difference wins',fmt(avg(val(t[0]) for t in x),prime.mean(),(orig-prime).mean()),sum((orig-prime).reshape(24,-1).mean(axis=1)>1e-10))
# Removing later transverse fields retains the immediate Q since [D,C]=0.
allcurves=[]
for t,c,r in zip(read('continuation'),read('control'),read('grid'),strict=True):
    assert [t[k] for k in ('seed','layer','k')]==[c[k] for k in ('seed','layer','k')]
    assert abs(val(c,'off')-val(r))<1e-10
    if t['layer']=='5':
        assert abs(val(c,'minus')-val(t))<1e-10
    if int(t['layer'])>=4:
        assert abs(val(c,'uniform')-val(t))<1e-10
    allcurves.append({**t,**c,'x':int(c['k'])/20})
save('example',allcurves[:40])
cstats=[]
for l in '12345':
    for k in ('off','Q','uniform','minus'):
        curves=np.array([val(t,k) for t in allcurves if t['layer']==l]).reshape(24,40)
        gap=curves[:,:20].max(axis=1)-curves[:,20:].max(axis=1)
        cstats.append(dict(layer=l,control=k,short=int(sum(gap>0)),mean_gap=gap.mean()))
    print('control layer',l,[(i['control'],i['short'],round(i['mean_gap'],6)) for i in cstats[-4:]])
save('control_stats',cstats)
for k in ('off','Q','uniform','minus'):
    print('example',k,max((t[k],t['k'],t['T']) for t in allcurves[:40]))
# First graph in file order. Each panel keeps the per-arm observed points.
save('front_example',[dict(arm=t['arm'],T=t['T'],Q=t['Q']) for t in front
                      if t['seed']==ids[0] and t['p']=='5' and t['method']=='GP'])
