from analysis import *
import os
def low():
    verify('low')
    data=read('low')
    t=calc(data)
    h=read('nominal')
    h=h[h['tail'].isin(['1','p3'])].pivot(index=['s','tail','a','q'],columns='k',values='Q')
    h['winner']=h.values.argmax(1)
    z=data.pivot(index=['s','tail','a','q','d'],columns='k',values='Q').join(h[['winner']])
    v=z[np.arange(1,9)].to_numpy()
    z['peak']=v.max(1);z['reuse']=v[np.arange(len(v)),z.winner]
    z['loss']=z.peak-z.reuse;z['diff']=((v.argmax(1)<4)!=(z.winner<4)).astype(int)
    t=t.merge(z.groupby(['s','tail','d'])[['peak','reuse','loss','diff']].mean().reset_index(),on=['s','tail','d'])
    save_df(t,'low_timing')
    x=pd.concat([read('sensitivity'),t])
    for key in ['B','drop','loss','peak','diff']:
        for tail in ('p3','1'):
            y=x[x['tail']==tail].groupby(['s','model'])[key].mean().unstack()
            ci(tail+'_'+key+'_area_minus_low',y.area-y.low)
    print(t.groupby('tail').agg(B=('B','mean'),before=('flip0','sum'),after=('flip1','sum'),peak=('peak','mean'),loss=('loss','mean'),diff=('diff','mean')))
    print(pd.DataFrame(stats).to_string(index=False))
    save_df(pd.DataFrame(stats),'low_intervals')
def more():
    os.chdir('secondary')
    import analysis
    for name in ['input','trace','nominal','device']:verify(name)
    analysis.graphs=read('graphs');analysis.ids=analysis.graphs.s.values
    analysis.R=np.random.default_rng(110241).integers(32,size=(20000,32))
    analysis.stats=[]
    t=calc(read('nominal'));save_df(t,'timing')
    a=calc(read('device'));save_df(a,'sensitivity')
    print(t.groupby('tail').agg(B=('B','mean'),pos=('pos','sum'),before=('flip0','sum'),after=('flip1','sum')))
    print(a.groupby('tail').agg(B=('B','mean'),pos=('pos','sum'),before=('flip0','sum'),after=('flip1','sum')))
    optim()
    y=read('optimization');analysis.stats=[]
    for reg,u in y.groupby('regime'):
        z=u.set_index('s')
        for label in ('full','free','always','half'):
            ci(reg+'_'+label+'_minus_screen',z['r_'+label]-z.r_screen)
        ci(reg+'_exceedance_005',(z.loss_screen>.005).astype(int))
    print(pd.DataFrame(analysis.stats).to_string(index=False))
    save_df(pd.DataFrame(analysis.stats),'intervals')
    os.chdir('..')
if __name__=='__main__':
    low();more()

