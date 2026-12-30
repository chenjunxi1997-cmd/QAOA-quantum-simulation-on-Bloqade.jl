from reuse import *
from pathlib import Path
p=Path('tables')
def tab(n):return pd.read_csv(p/(n+'.csv'))
def near(a,b,t=5.1e-7):np.testing.assert_allclose(a,b,rtol=0,atol=t)
def check():
    main=tab('reuse').query('k==4 and clock==1')
    near(main.pulse,[.003221,.006659])
    near(main.sector,[.001607,.001588])
    near(main.switch*100,[10.52,10.21],.005)
    near(main.mismatch*100,[26.25,46.67],.005)
    near(main.peak,[.56399,.54050],.000005)
    near(main.hat_pulse,[.00335,.00749],.000005)
    print('Fixed timing')
    print(main.round(6).T)
    print('Budget breakdown')
    u=tab('reuse_contrast').query("test=='spacing_fixed'").set_index('metric')
    assert u.loc['peak','negative']==49
    near(u.loc['pulse',['delta','low','high']].astype(float),[.003438,.001652,.005235])
    close=tab('choice').pivot(index='u',columns='method',values='regret')
    near(close[['nominal','AE','plug','known']].values,[[.001426,.001043,.001043,.000854],[.002862,.002290,.002303,.001703]])
    table=read('summary/presentation.csv').query("panel=='M' and n==0").set_index('method')
    picks=['Nominal','Linear','Pair','Quadratic','E','AS3','AE','Plug','Score']
    x=table.loc[picks,['error','reversal','index','loss']].to_numpy()*np.array([100,100,100,1000])
    rows=Path('tables/predictors.tex').read_text().splitlines()
    y=np.array([[float(o) for o in r.split('\\')[0].split('&')[1:]] for r in rows if '&' in r])
    print('Main table residual',np.max(abs(x-y)))
    print(pd.DataFrame(x,index=picks).round(5).to_string())
    near(x,y,.000501)
    assert read('summary/primary.csv').passed.tolist()==[True,True,True,False]
    r=read('summary/radii.csv')
    a=r.groupby('n')[['dynamic_abs','geo_abs']].mean()
    near((a.dynamic_abs/a.geo_abs).values,[9.3,8.0],.05)
    assert (r[['certified','cert_uncertain']]==0).all().all()
    g=read('data/graphs.csv')
    assert g.s.nunique()==75 and sum(g.draws)*64==34240
    ss=read('summary/precision.csv')
    assert sum(ss.above_allowance)==332 and sum(ss.sector_changes+ss.index_changes+ss.switch_changes)==0
    logs=[]
    for r in g.itertuples():
        e=data('exact_'+str(r.s))
        Y=e['gold'].reshape(-1,2,2,2,8)
        m=Y.argmax(-1)
        assert np.array_equal(sum(compute(Y,k)['switch'].astype(int) for k in range(1,8)),abs(m[...,0]-m[...,1]))
        pp=data('pred_'+str(r.s))
        y=pp['main']+(e['Q0']-(4*pp['base'][1]-pp['base'][0])/3)
        f=y.argmax(-1)<4
        if r.panel=='L': assert np.array_equal(f,e['plug'].argmax(-1)<4)
        logs.append([r.panel,r.n,np.sum(f!=(e['gold'].argmax(-1)<4)),f.size])
    print(pd.DataFrame(logs,columns=['panel','n','miss','total']).groupby(['panel','n']).sum())
    z=zipfile.ZipFile('archive/Stage11_source.zip')
    n=0
    for root in ['data/','secondary/data/']:
        u=pd.read_csv(z.open(root+'search.csv'),float_precision='round_trip')
        for (s,r,q),a in u.groupby(['s','regime','q']):
            v=a[a.arm=='pilot']; win=v.loc[v.Q.idxmax()];chosen='S' if win.g1<=1000 else 'L'
            x=a[a.arm==chosen];y=a[a.arm=='U']
            assert len(y)==len(x)==64
            assert np.array_equal(x.iloc[:,5:16].values,y.iloc[:,5:16].values)
            n+=1
        print(root,pd.read_csv(z.open(root+'optimization.csv')).groupby('regime')[['r_pilot','r_full','r_free','r_screen','r_half']].mean().round(6))
    assert n==552
    print('Matched trajectory pairs',n)
    print('PASS')
if __name__=='__main__':check()
