"""Paired graph analysis using only archived arrays and the declared random streams."""
from common import *
from scipy.stats import chi2
def graphs_for(p): return read('graphs').query("panel==@p").sort_values('s').reset_index(drop=True)
def get(s):
    return [dict(np.load(D/f'{t}_{s}.npz')) for t in ['design','pred','exact']]
def decision(y):return y.argmax(-1)<4
def loss(y,g):
    return g.max(-1)-np.take_along_axis(g,y.argmax(-1)[...,None],axis=-1).squeeze(-1)
def fixed(y,q):
    j=np.arange(8);I=q[:,:4].argmax(1);J=q[:,4:].argmax(1)+4
    return y[:,j,I]>=y[:,j,J]
def stats(y,g,q,plug):
    d,b=decision(y),decision(g)
    return dict(error=(d!=b).mean(),reversal=(switch(d)!=switch(b)).mean(),index=(y.argmax(-1)!=g.argmax(-1)).mean(),
        loss=loss(y,g).mean(),achieved=(g.max(-1)-loss(y,g)).mean(),any_error=(d!=b).any(1).mean(),
        mae=abs(y-g).mean(),fixed=(fixed(y,q)!=b).mean(),plug_mae=abs(y-plug).mean(),plug_err=(d!=decision(plug)).mean(),
        plug_max=abs(y-plug).max())
def basic(s):
    m,p,z=get(s)
    n=int(tables()[2].loc[s].n)
    q=z['Q0'];v=p['series'];base=p['base']
    anchor=q-(4*base[1]-base[0])/3
    r={'Nominal':np.broadcast_to(q,z['gold'].shape),'Plug':z['plug'],'AE':p['main']+anchor,'E':p['main']}
    for l in [1,2,3]:
        r['S%d'%l]=v[:,l-1];r['AS%d'%l]=v[:,l-1]+q-base[l-1]
    for k in ['Strength','Score','Random','rawshift','corrected']+['k%d'%i for i in range(1,n+1)]:
        if k in p:r[k]=p[k]+anchor
    return m,p,z,r
def disp(s,n,R,mask):
    idx=(((int(mask)>>np.arange(n))&1)==1)
    d=np.array([.08*rng(s,3,r).normal(size=(n,3))+.02*rng(s,4,r).normal(size=(n,3)) for r in range(R)])
    d[:,~idx]=0
    return d*16/17
def calculations(s,m,p,z,r):
    x,j,w=layout(s);n=len(j);mask=int(z['mask']);R=len(z['plug'])
    i,k=np.triu_indices(n,1)
    d=disp(s,n,R,mask)
    with np.load(rootfile(s)) as f:grad=f['grad'];pair=f['pair']
    q=z['Q0'];b1=np.einsum('hkid,rid->rhk',grad,d)
    h=1/16
    b2=(z['plus']+z['minus']-2*q)/(2*h*h)
    b2fine=(z['p2']+z['m2']-2*q)/(2*(h/2)**2)
    est=(z['plus']-z['minus'])/(2*h)
    estfine=(z['p2']-z['m2'])/h
    a=x[i]-x[k];v=d[:,i]-d[:,k]
    r2=(a*a).sum(-1);u=(v*a).sum(-1)/r2;t=(v*v).sum(-1)/r2
    J=j[i,k]
    j1=-6*J*u;j2=J*(-3*t+24*u*u)
    dj=np.array([coupling(x+u0)[i,k] for u0 in d])-J
    proj=lambda a:np.einsum('hkl,rl->rhk',pair,a)
    assert np.max(abs(proj(j1)-b1))<1e-12
    geo=proj(j2)
    r.update(Linear=q+b1,Quadratic=q+b1+b2,Geometry2=q+b1+geo,Pair=q+proj(dj))
    # Oscillation of 4*sum B_ij n_i n_j. Common phase removed exactly.
    occ=((np.arange(1<<n)[:,None]>>np.arange(n))&1)
    prod=4.*(occ[:,i]*occ[:,k]).T
    osc=lambda a:np.ptp(a@prod,axis=1)
    T=(1.47+np.arange(1,9)/4)[None,:].repeat(8,axis=0);T[[2,3,6,7]]=3.47
    # Total time = .15+.20+4*.155+.25+.25+x+alpha*(2-x).
    o,ol,o2,o3=[osc(b)[:,None,None] for b in [dj,j1,dj-j1,dj-j1-j2]]
    radius=.5*(T*o3+T*T/2*(o+ol)*o2+T**3/6*o**3)
    radius=np.minimum(1.,radius)
    err=abs(z['plug']-r['Quadratic'])
    assert np.max(err-radius)<2e-6
    def certify(y,rad):
        lo,hi=y-rad,y+rad
        return ((lo[...,:4].max(-1)>hi[...,4:].max(-1))|(lo[...,4:].max(-1)>hi[...,:4].max(-1)))
    certified=certify(r['Quadratic'],radius+2e-6)
    assert not np.any(certified&(decision(r['Quadratic'])!=decision(z['plug'])))
    # Uniform posterior displacement bound for all 64 entries.
    sd=np.where((mask>>np.arange(n))&1,.08/np.sqrt(17),.08)
    rho=np.sqrt((sd[i]**2+sd[k]**2)*chi2.ppf(1-.05/len(i),3))
    rr=np.linalg.norm(a+v,axis=2)
    assert np.min(rr-rho)>0
    delta=K6*((rr-rho)**-6-rr**-6)
    env=np.minimum(1.,2*T*delta.sum(-1)[:,None,None])
    twin=decision(z['twin']);true=decision(z['gold']);D0=(twin!=true).mean()
    top=lambda a:np.stack([a[...,:4].argmax(-1),a[...,4:].argmax(-1)],-1)
    return dict(D=D0,max2step=abs(b2fine-b2[:1]).max(),max1step=abs((4*estfine-est[:1])/3-b1[:1]).max(),
                geo_abs=abs(geo).mean(),dynamic_abs=abs(b2-geo).mean(),quad_abs=abs(b2).mean(),
                omitted=abs(r['Quadratic']-z['plug']).mean(),radius=radius.mean(),certified=certified.mean(),
                uncertainty=env.mean(),cert_uncertain=certify(z['plug'],env).mean(),
                switched=(top(z['gold'])!=top(q)).any(-1).mean(),
                switchedplug=(top(z['plug'])!=top(q)).any(-1).mean(),
                mismatch=(fixed(z['gold'],q)!=true).mean(),step_max=err.max(),radius_violation=(err>radius+2e-6).sum())
def splits(g):
    shape=g.shape[:-2]
    q=g.max(-1).reshape(*shape,2,2,2)
    sw=switch(decision(g)).reshape(*shape,2,2)
    return sw,q
def primary_boot(t,graphs,seed=250301,B=20000):
    z=graphs.reset_index(drop=True); gen=np.random.default_rng(seed)
    y=t.loc[z.s].to_numpy()
    a=np.zeros((B,y.shape[1]))
    for _,g in z.groupby(['n','f']):
        idx=gen.choice(g.index,(B,len(g)))
        a+=y[idx].mean(1)/z.n.nunique()/z[z.n==g.n.iloc[0]].f.nunique()
    return t.loc[z.s].groupby(z.n.values).mean().mean().values,a
def detail(idrow,r,z,metrics,regimes,margin):
    p=idrow['panel'];n=idrow['n']
    g=z['gold'];q=z['Q0'];plug=z['plug']
    for name,y in r.items():
        metrics.append(dict(**idrow,method=name,**stats(y,g,q,plug)))
    if p=='S':
        for name,y in r.items():
            if name in ['Nominal','Plug','AE','AS3']:
                metrics.append(dict(**{**idrow,'panel':'SJ'},method=name,**stats(y,z['joint'],q,plug)))
    sw,pks=splits(g)
    sp=switch(decision(r['AE'])).reshape(-1,2,2)
    for u in range(2):
        for a in range(2):
            c=pks[:,u,a,0]-pks[:,u,a,1]
            regimes.append(dict(**idrow,u=u,clock=a,sw=sw[:,u,a].mean(),pred=sp[:,u,a].mean(),
                 rev_error=(sp[:,u,a]!=sw[:,u,a]).mean(),adv=c.mean(),absadv=abs(c).mean(),peak=pks[:,u,a].mean(),
                 last=(g.argmax(-1).reshape(-1,2,2,2)[:,u,a]==7).mean()))
    for name in ['Nominal','AE','Plug','Linear','Quadratic','AS3','Score','Strength']:
        if name not in r:continue
        y=r[name];l=loss(y,g)
        mg=abs(gap(g))
        for band in [0,1,2]:
            t=np.digitize(mg,[.005,.02])==band
            margin.append(dict(**idrow,method=name,band=band,count=int(t.sum()),wrong=int((decision(y)!=decision(g))[t].sum()),
                               loss_sum=l[t].sum(),all_loss=l.sum()))

def inference(a,aux):
    gg=graphs_for('M')
    m=a[a.panel=='M']
    wide=lambda f:m.pivot(index='s',columns='method',values=f)
    e=wide('error');l=wide('loss')
    t=pd.DataFrame({'P1':e.Linear-e.AE,'P2':l.Linear-l.AE,'P3':e.AE-e.Plug,'P4':e.AE})
    est,u=primary_boot(t,gg)
    bounds=np.quantile(u,[.00625,.99375],axis=0)
    passv=[bounds[0,0]>0,bounds[0,1]>0,bounds[1,2]<.005,bounds[1,3]<.05]
    out0=pd.DataFrame(dict(test=t.columns,estimate=est,lo=bounds[0],hi=bounds[1],passed=passv))
    print(out0.to_string(index=False));write(out0,'primary')
    tests=[];risk=[];bb=[]
    for n in [0,10,12]:
        gr=gg if not n else gg[gg.n==n]
        for field in ['error','loss','reversal','index','plug_mae']:
            x=wide(field)
            names=['Nominal','Plug','Linear','Pair','Geometry2','Quadratic','Score','Strength','Random','E','AS3','AS2','S3']
            tab=x[names].sub(x.AE,axis=0)
            tab['AE_absolute']=x.AE
            tab['Linear_vs_Quadratic']=x.Linear-x.Quadratic
            v,arr=primary_boot(tab,gr)
            b=np.quantile(arr,[.025,.975],axis=0)
            for k,lab in enumerate(tab.columns):
                tests.append([n,field,lab,v[k],b[0,k],b[1,k]])
        d=aux.set_index('s')[['D']].copy()
        d['Plug']=e.Plug;d['AE']=e.AE
        z,sim=primary_boot(d,gr)
        b=np.quantile(sim,[.025,.975],axis=0)
        low=lambda d:.5*(1-np.sqrt(max(0,1-2*d)))
        risk.append([n,z[0],b[0,0],b[1,0],low(z[0]),low(b[0,0]),low(b[1,0]),z[1],z[2]])
        if n>0:
            kk=[0,n//4,n//2,n*3//4,n]
            names=['Nominal','k%d'%kk[1],'AE','k%d'%kk[3],'k%d'%n]
            v,arr=primary_boot(e[names],gr)
            radius=np.quantile(abs(arr-v).max(1),.95)
            for i,k in enumerate(kk):
                xn=names[i]
                sub=m[(m.method==xn)&(m.n==n)]
                bb.append([n,k,v[i],max(0.,v[i]-radius),v[i]+radius,sub.loss.mean(),sub.reversal.mean(),sub['index'].mean()])
    for d,c,f in [(tests,'n metric contrast estimate lo hi','pairs'),(risk,'n D lo hi lower lower_lo lower_hi plugin AE','ambiguity'),(bb,'n sites error lo hi loss reversal index','budgets')]:
        write(pd.DataFrame(d,columns=c.split()),f)
def timing(idrow,m,p,z):
    n=idrow['n']
    xx=p['tm'];sel=xx[:,1]=='main'
    def clocks(mask):
        return [xx[mask&(xx[:,2]==str(a)),3].astype(float).mean() for a in range(1,4)]
    raw=z['tm'];nom=raw[0,-1];exact=raw[raw[:,1]==1,-1].mean()
    s1,s2,s3=clocks(sel);u1,u2,u3=clocks(xx[:,1]=='base')
    grad=float(m['grad_info'][2]) if 'grad_info' in m else 0
    return dict(**idrow,T0=nom,Tplug=exact,TS1=s1,TS2=s2,TS3=s3,TE=s1+s2,
        Tgrad=grad,Tselect=float(m.get('topt',m['tstrength'])),Tstrength=float(m['tstrength']),
        T0E=u1+u2,T0S3=u3,two=raw[np.isin(raw[:,1],[5,6]),-1].sum()/len(z['plug']),
        **{'totalAE%d'%a:grad+float(m.get('topt',m['tstrength']))+nom+u1+u2+a*(s1+s2) for a in [1,8,32]},
        **{'totalPlug%d'%a:grad+float(m.get('topt',m['tstrength']))+a*exact for a in [1,8,32]})
def summarize(a):
    s=a.groupby(['panel','n','method']).mean(numeric_only=True).reset_index().drop(columns=['s','f'])
    g=s[s.panel=='M'].groupby('method').mean(numeric_only=True).reset_index()
    g['panel']='M';g['n']=0
    l=s[s.panel=='L'].groupby('method').mean(numeric_only=True).reset_index()
    l['panel']='L';l['n']=0
    return pd.concat([s,g,l],ignore_index=True)
def main():
    for k in ['PLAN','input','prep','direct','split','masksM','masksLS','predM','predLS','exactM','exactLS','analysis']:verify(k)
    a=[];reg=[];b=[];c=[];tm=[]
    for v in read('graphs').itertuples():
        s=v.s
        m,p,z,r=basic(s)
        key=dict(s=s,n=v.n,panel=v.panel,f=v.f)
        if v.panel=='M':
            c.append(dict(**key,**calculations(s,m,p,z,r)))
        detail(key,r,z,a,reg,b);tm.append(timing(key,m,p,z))
    a=pd.DataFrame(a);b=pd.DataFrame(b);c=pd.DataFrame(c);reg=pd.DataFrame(reg);tm=pd.DataFrame(tm)
    for name,q in [('bygraph',a),('methods',summarize(a)),('radii',c),('times',tm),('clock_graph',reg),('margin_graph',b)]:
        write(q,name)
    inference(a,c)
    margin=b.groupby(['panel','n','method','band']).sum(numeric_only=True).reset_index().drop(columns=['s','f'])
    margin['error']=margin.wrong/margin['count'];margin['loss']=margin.loss_sum/margin['count'];margin['share_loss']=margin.loss_sum/margin.all_loss
    write(margin,'margin')
    write(reg.groupby(['panel','n','u','clock']).mean(numeric_only=True).reset_index().drop(columns=['s','f']),'clocks')
    changes=[]
    for p0 in ['M','L','S']:
        graph=graphs_for(p0);a=reg[reg.panel==p0]
        for u in [0,1]:
            for fld in ['sw','pred','adv','absadv','peak','rev_error']:
                w=a[a.u==u].pivot(index='s',columns='clock',values=fld)
                w['diff']=w[1]-w[0]
                est,sim=primary_boot(w,graph)
                lo,hi=np.quantile(sim[:,2],[.025,.975])
                changes.append([p0,u,fld,*est,lo,hi])
    write(pd.DataFrame(changes,columns='panel u field early transferred diff lo hi'.split()),'clock_contrast')
    print('done')
if __name__=='__main__':main()
