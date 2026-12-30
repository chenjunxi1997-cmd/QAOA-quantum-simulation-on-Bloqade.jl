from analyze import *
def main():
    for k in ['PLAN','analysis','predM','exactM','extra']:verify(k)
    cases=graphs_for('M')
    rows=[];choices=[]
    for v in cases.itertuples():
        m,p,z,r=basic(v.s)
        a=r['AE'];e=r['E']
        for target in ['gold','twin','plug']:
            g=z[target]
            be=decision(e)!=decision(g);ba=decision(a)!=decision(g)
            rows.append([v.s,v.n,v.f,target,be.mean(),ba.mean(),be.mean()-ba.mean(),(be&~ba).sum(),(ba&~be).sum(),
                    loss(e,g).mean(),loss(a,g).mean(),(loss(e,g)-loss(a,g)).mean()])
        for name in ['main','Strength','Random','Score']:
            choices.append([v.s,v.n,v.f,name,(decision(p[name])!=decision(z['gold'])).mean(),loss(p[name],z['gold']).mean()])
    df=pd.DataFrame(rows,columns='s n f target E AE diff Eonly AEonly lossE lossAE lossdiff'.split())
    write(df,'follow_graph')
    out0=[]
    for t,b in df.groupby('target'):
        cols=['E','AE','diff','lossE','lossAE','lossdiff']
        est,sim=primary_boot(b.set_index('s')[cols],cases)
        l,h=np.quantile(sim,[.025,.975],axis=0)
        out0.append([t,*est,l[2],h[2],l[5],h[5],b.Eonly.sum(),b.AEonly.sum()])
    dd=pd.DataFrame(out0,columns='target E AE diff lossE lossAE lossdiff errlo errhi losslo losshi Eonly AEonly'.split())
    print(dd.to_string(index=False));write(dd,'follow')
    df=pd.DataFrame(choices,columns='s n f mask error loss'.split());write(df,'raw_graph')
    y=df.groupby(['n','mask'])[['error','loss']].mean().groupby('mask').mean().reset_index()
    print(y);write(y,'raw')
if __name__=='__main__':main()
