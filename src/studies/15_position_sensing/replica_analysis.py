from common import *
def holdout():
    root=Path('holdout/data')
    d=read('replica',root)
    g=read('graphs',root)
    v=d.groupby(['s','n','method','estimator']).mean(numeric_only=True).reset_index()
    v=v.merge(g[['s','f']],on='s',validate='many_to_one')
    write(v,'hold_graph')
    y=v.groupby(['n','method','estimator']).mean(numeric_only=True).reset_index()
    write(y,'hold_methods')
    print(y[['n','method','estimator','k','error','sw_err','peak_err','loss','disagreement']].round(6).to_string(index=False))
    r=[];tests=[]
    for n in [10,12]:
        z=g[g.n==n].sort_values('s').reset_index(drop=True)
        rng=np.random.default_rng(150402)
        idx=np.hstack([rng.choice(a.index,(20000,len(a))) for _,a in z.groupby('f')])
        w=v[v.n==n].pivot(index='s',columns=['estimator','method'],values='error').loc[z.s]
        def CI(y):return [y.mean(),*np.quantile(y.values[idx].mean(1),[.025,.975])]
        def lower(d):return .5*(1-np.sqrt(max(0.,1-2*d)))
        for m in ['Small','Risk']:
            q=v[(v.n==n)&(v.method==m)&(v.estimator=='plug')].set_index('s').loc[z.s]
            a,b,c=CI(q.disagreement)
            u,l,h=CI(q.error)
            r.append([n,m,int(q.k.iloc[0]),a,b,c,lower(a),lower(b),lower(c),u,l,h])
        for est in ['linear','plug']:
            for name in ['Strength','Random','Gap','Score','All','Zero','Small']:
                t=w[est,name]-w[est,'Risk']
                tests.append([n,est,name,*CI(t)])
        tests.append([n,'plug','linearRisk',*CI(w['linear','Risk']-w['plug','Risk'])])
    b=pd.DataFrame(r,columns='n method k D D_lo D_hi lower lower_lo lower_hi plugin plugin_lo plugin_hi'.split())
    print(b.round(6).to_string(index=False));write(b,'twins')
    t=pd.DataFrame(tests,columns='n estimator baseline diff lo hi'.split())
    write(t,'hold_pairs');print(t[t.estimator=='plug'].round(6).to_string(index=False))
if __name__=='__main__':holdout()
