from analysis import *
from validate import Lab
class LabControl(Lab):
    def __init__(self,s,d,control):
        super().__init__(s,d,'area')
        self.high=control
    def pulse(self,w,t,z,first=False,last=False):
        if self.high not in ('area','prep' if first else 'mix'):
            z=z*(.5 if round(t*1000)<150 else 1-.05/t)
        return super().pulse(w,t,z,first,last)
if __name__=='__main__':
    for k in ['low','prep','mix','factors','device','nominal']:verify(k)
    x=read('device').query("model=='area'")
    x=pd.concat([x]+[read(k) for k in ('low','prep','mix')])
    s=graphs.query('n==10 and f==5').s.iloc[0];errs=[]
    for m in ['low','prep','mix','area']:
        lab=LabControl(s,1,m)
        for t in ['p3','1']:
            for q in (0,1):
                a=x[(x.s==s)&(x.d==1)&(x['tail']==t)&(x.q==q)&(x.model==m)&(x.k==3)&(x.a==1)]
                errs.append(abs(a.Q.item()-lab.score(point(s,t,1,q,3,True))))
    print('factor checks',len(errs),max(errs));assert max(errs)<1e-10
    v=read('nominal');h=v[v['tail'].isin(['1','p3'])].pivot(index=['s','tail','a','q'],columns='k',values='Q')
    h['winner']=h.values.argmax(1)
    z=x.pivot(index=['s','tail','a','q','d','model'],columns='k',values='Q').join(h[['winner']])
    v=z[np.arange(1,9)].to_numpy()
    z['peak']=v.max(1);z['reuse']=v[np.arange(len(v)),z.winner]
    z['loss']=z.peak-z.reuse;z['diff']=((v.argmax(1)<4)!=(z.winner<4)).astype(int)
    t=calc(x).merge(z.groupby(['s','tail','d','model'])[['peak','reuse','loss','diff']].mean().reset_index(),on=['s','tail','d','model'])
    save_df(t,'factorial')
    print(t.groupby(['tail','model']).agg(B=('B','mean'),before=('flip0','sum'),after=('flip1','sum'),peak=('peak','mean'),loss=('loss','mean'),diff=('diff','mean')).to_string())
    for k in ['B','drop','loss','peak','diff']:
        for tail in ('p3','1'):
            y=t[t['tail']==tail].groupby(['s','model'])[k].mean().unstack()
            ci(tail+'_'+k+'_prep',(y.prep-y.low+y.area-y.mix)/2)
            ci(tail+'_'+k+'_mix',(y.mix-y.low+y.area-y.prep)/2)
            ci(tail+'_'+k+'_interaction',y.area-y.mix-y.prep+y.low)
    print(pd.DataFrame(stats).to_string(index=False))
    save_df(pd.DataFrame(stats),'factor_intervals')
