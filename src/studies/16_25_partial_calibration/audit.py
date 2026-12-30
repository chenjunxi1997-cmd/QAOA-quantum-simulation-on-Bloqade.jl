"""Manifest checks, independent ODE and product comparisons, and direct table rescore."""
from analyze import *
def verify_inputs():
    seen=set(read('past',Path('.')).digest)
    assert len(seen)==377
    a=read('attempts');g=read('graphs')
    assert set(a[a.keep==1].s)==set(g.s) and len(g)==75
    assert g.groupby('panel').draws.sum().to_dict()=={'L':55,'M':400,'S':80}
    ii=[];cnt=0
    for v in g.itertuples():
        s=v.s;n=int(v.n);i,k=np.triu_indices(n,1)
        x,j,w=layout(s)
        vals=read('edges');vals=vals.loc[vals.s==s,'w'].values
        sig=hashlib.sha256(vals.astype('<f8').tobytes()).hexdigest()
        assert sig not in seen;seen.add(sig)
        assert j[w>0].min()>j[w==0].max()
        A=(w>0).astype(float); assert (np.linalg.matrix_power(np.eye(n)+A,n)>0).all()
        assert any(np.trace(np.linalg.matrix_power(A,z))>0 for z in range(3,n+1,2))
        if v.f==5:assert (A.sum(0)==3).all()
        if v.f==6:assert A.sum(0).max()<=5
        M,p,z,r=basic(s)
        mask=M['Risk' if v.panel=='M' else 'Strength'][n//2]
        assert int(mask)==z['mask'] and int(mask).bit_count()==n//2
        assert np.all(p['mask_main']==mask)
        assert int(M['Strength'][n//2])==int((1<<np.argsort(-j.sum(1),kind='stable')[:n//2]).sum())
        assert z['gold'].shape==(v.draws,8,8)
        assert z['dr']<1e-10 and p['dr']<1e-10
        assert np.isfinite(z['gold']).all() and np.isfinite(r['AE']).all()
        assert np.all((z['gold']>=0)&(z['gold']<=1))
        assert np.max(abs(p['main']-(4*p['series'][:,1]-p['series'][:,0])/3))<1e-14
        assert abs(r['AE']-z['Q0']-(p['main']-(4*p['base'][1]-p['base'][0])/3)).max()<1e-13
        if v.panel=='M':
            details=calculations(s,M,p,z,r)
            assert np.min(r['Quadratic'])>0 and np.max(r['Quadratic'])<1 and details['radius_violation']==0
            assert np.array_equal(M['Score'],np.r_[0,np.cumsum(1<<np.argsort(-(nominal(s)[1]**2).sum((0,1,3)),kind='stable'))])
            for m in ['Score','Strength']:
                assert np.all(p['mask_'+m]==M[m][n//2])
            for m in ['k%d'%k for k in [n//4,n*3//4,n]]:
                assert np.all(p['mask_'+m]==M['Risk'][int(m[1:])])
            for q in p['mask_Random']:assert int(q).bit_count()==n//2
            assert np.all(p['k%d'%n].shape==np.array(z['gold'].shape))
        for key in ['Nominal','AE','Plug','AS3']:
            y=r[key]
            assert ((gap(y)>=0)==decision(y)).all()
            bad=((gap(y)>=0)!=(gap(z['gold'])>=0))
            chosen=np.array([[z['gold'][b,h,np.argmax(y[b,h])] for h in range(8)] for b in range(v.draws)])
            ref=np.max(z['gold'],axis=-1)-chosen
            assert ref.min()>=-1e-13
            assert (ref<=2*abs(y-z['gold']).max(-1)+1e-14).all()
            ii.append((s,key,bad.mean(),ref.mean()))
            cnt+=bad.size
    df=pd.DataFrame(ii,columns='s method bad shortfall'.split())
    df=df.merge(read('bygraph',out).query("panel!='SJ'"),on=['s','method'],validate='one_to_one')
    assert (df.bad-df.error).abs().max()<1e-14 and (df.shortfall-df.loss).abs().max()<1e-14
    print('PASS 75 unique new weighted targets, 535 base fields and',cnt,'rescored decisions')
def independent():
    d=read('independent')
    rows=[]
    for v in d.itertuples():
        s=v.s;h=v.h;k=v.k
        m,p,z=get(s)
        a,b,c=np.nan,np.nan,np.nan
        if v.mode=='split':a=p['series'][0,1,h,k]
        if v.mode=='gold':a=z['gold'][0,h,k]
        if v.mode=='jet':
            a=z['Q0'][h,k]
            delta=disp(s,v.n,1,z['mask'])[0]
            b=(nominal(s)[1][h,k]*delta).sum()
            step=1/16
            c=(z['plus'][0,h,k]+z['minus'][0,h,k]-2*a)/(2*step**2)
            fine=(z['p2'][0,h,k]+z['m2'][0,h,k]-2*a)/(2*(step/2)**2)
            refined=(4*fine-c)/3
        rows.append((s,v.n,v.mode,h,abs(a-v.Q),abs(b-v.d1),abs(c-v.d2),abs(refined-v.d2) if v.mode=='jet' else np.nan,v.norm))
    f=pd.DataFrame(rows,columns='s n mode h Qerr d1err d2err richerr norm'.split())
    print(f.groupby('mode').size(),f.groupby('mode').max().to_string(),sep='\n')
    assert len(f)==88 and f.Qerr.max()<1e-9 and f.d1err.max()<1e-9 and f.richerr.max()<1e-6
    write(f,'independent_checks')
def costing():
    b=read('benchmark')
    assert len(b)==120
    x=b.groupby(['n','s','method']).seconds.median().unstack().reset_index()
    x['plug_over_AE']=x.Plug/x.AE
    x['AS3_over_AE']=x.AS3/x.AE
    write(x,'serial');print(x.groupby('n').mean().to_string())
    t=read('times',out)
    write(t.drop(columns=['s','f']).groupby(['panel','n']).mean().reset_index(),'cost')
if __name__=='__main__':
    for k in Path('.').glob('*.sha256'):verify(k.stem)
    verify_inputs();independent();costing()
    print('PASS')

