"""One index for both signs under symmetric scoring, versus copying a sign-specific optimum."""
from reuse import *
out=[]
for r in read('data/graphs.csv').itertuples():
 e=data('exact_'+str(r.s));p=data('pred_'+str(r.s))
 ae=p['main']+(e['Q0']-(4*p['base'][1]-p['base'][0])/3)
 for u in [0,1]:
    def sel(y):return y[...,u*4+2:u*4+4,:]
    G=sel(e['gold']); Y=G.mean(axis=1)
    opts={'nominal':sel(e['Q0']),'AE':sel(ae),'known':G,'plug':sel(e['plug'])}
    if r.panel=='M':
        for name in ['Strength','Score','Random']:
            opts[name]=sel(p[name]+(e['Q0']-(4*p['base'][1]-p['base'][0])/3))
    def take(j):return Y[np.arange(len(Y)),j]
    target=G.max(-1).mean(-1)
    for name,y in opts.items():
        rec=dict(s=r.s,n=r.n,panel=r.panel,f=r.f,u=u,method=name)
        j=y.mean(-2).argmax(-1)
        joint=target-take(j)
        random=target-.5*(take(y[...,0,:].argmax(-1))+take(y[...,1,:].argmax(-1)))
        assert np.min(joint)>-1e-14
        out.append(dict(**rec,regret=joint.mean(),excess=(Y.max(-1)-take(j)).mean(),random=random.mean(),gain=(random-joint).mean()))
df=pd.DataFrame(out)
df.to_csv('tables/choice_graph.csv',index=False)
m=df[df.panel=='M']
q=m.groupby(['n','u','method'])[['regret','excess','random','gain']].mean().groupby(['u','method']).mean()
print(q.round(7))
q.to_csv('tables/choice.csv')
old=pd.read_csv('tables/reuse.csv')
old=old[(old.k==4)&(old.clock==1)].sort_values('u')
assert np.max(abs(old['index'].values-q.xs('known',level=1).regret.values))<1e-14
assert np.max(abs(old.pulse.values/2-q.xs('known',level=1).random.values))<1e-14
