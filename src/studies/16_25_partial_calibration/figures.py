from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator
import numpy as np,pandas as pd
def read(n):return pd.read_csv(n+'.csv',float_precision='round_trip')
C='#00756f';D='#bb481e';N='#162f50';G='#52677c';P='#695688';light='#dce6ea';pale='#e6f4f3'
plt.rcParams.update({'font.size':8.7,'axes.labelsize':8.7,'axes.titlesize':9.2,'axes.titleweight':'bold',
'text.color':N,'axes.edgecolor':G,'axes.labelcolor':N,'xtick.color':G,'ytick.color':G,'axes.linewidth':.62,
'axes.spines.top':False,'axes.spines.right':False,'xtick.major.size':2.8,'ytick.major.size':2.8,'legend.fontsize':7.4,
'pdf.fonttype':42,'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','axes.titlepad':6})
Path('fig').mkdir(exist_ok=True)
def save(f,name):
    f.savefig('fig/'+name+'.pdf',bbox_inches='tight',pad_inches=.05,metadata={'CreationDate':None})
    plt.close(f)
def start(a,label):a.set_title(label,loc='left')
def bg(a):a.set_axisbelow(True);a.grid(axis='y',color=light,lw=.5)
def pair(r,h=2.28,gap=.32):
    return plt.subplots(1,2,figsize=(7.1,h),gridspec_kw={'wspace':gap,'width_ratios':r})
s=read('summary/methods')
def table(p,n):return s[(s.panel==p)&(s.n==n)].set_index('method')
def horiz(a,labels,v,col,fmt='%.2f',log=False):
    xx=np.arange(len(v));v=np.asarray(v,dtype=float)
    a.barh(xx,v,color=col,height=.64)
    a.set_yticks(xx,labels);a.invert_yaxis()
    a.set_axisbelow(True);a.grid(axis='x',color=light,lw=.5)
    if log:
        a.set_xscale('log');a.set_xlim(max(1e-10,min(v)*.36),max(v)*1.6)
    else:
        mx=max(max(v),1e-9);a.set_xlim(0,mx*1.27)
        if fmt:
            for i,z in enumerate(v):a.text(z+mx*.028,i,fmt%z,va='center',fontsize=8)
def two(a,lab,v,u,cl=C,cr=P):
    x=np.arange(len(lab))
    a.barh(x-.18,v,color=cl,height=.32,label='10 atoms');a.barh(x+.18,u,color=cr,height=.32,label='12 atoms')
    a.set_yticks(x,lab);a.invert_yaxis()
    a.set_axisbelow(True);a.grid(axis='x',color=light,lw=.55)
def legend(f,a):
    h,l=a.get_legend_handles_labels()
    f.legend(h,l,ncol=len(h),bbox_to_anchor=(.5,-.106),loc='upper center',frameon=False)
m=table('M',0)
t=read('summary/radii')
f,(a,b)=pair([1,1],2.08,.40)
q=['Linear','Pair','Geometry2','Quadratic','AE'];la=['Linear','Pair law','Geometry 2','Full order 2','Anchored E']
v=m.loc[q]
start(a,'(a)   Error at estimated positions')
horiz(a,la,v.plug_mae*1000,[G,G,G,P,C],'%.3f');a.set_xlabel('Mean absolute score error  (× 1000)')
start(b,'(b)   Second-order terms')
x=t.geo_abs*1e3;y=t.dynamic_abs*1e3
for n,col in [(10,C),(12,P)]:
    sel=t.n==n;b.scatter(x[sel],y[sel],c=col,label='%d atoms'%n,s=16,alpha=.84,linewidths=0)
ma=max(x.max(),y.max())*1.08
b.plot([0,ma],[0,ma],lw=.95,color=G,ls='--')
b.set(xlabel='Mean |geometric term|  (× 1000)',ylabel='Mean |dynamical term|  (× 1000)',xlim=(0,max(x)*1.17),ylim=(0,ma))
bg(b);b.legend(frameon=False,loc='best',fontsize=7.6,handlelength=1)
save(f,'F1')
f,(a,b)=pair([1,1],2.22,.44)
q=['S1','AS1','S2','AS2','S3','AS3','E','AE']
v=m.loc[q];c=[G,P,G,P,G,P,G,C]
start(a,'(a)   Numerical approximation')
horiz(a,q,v.plug_mae,c,log=True);a.set_xlabel('Mean absolute error vs full plug-in')
start(b,'(b)   Physical classification')
horiz(b,q,v.error*100,c);b.set_xlabel('Sector error vs hidden geometry (%)')
save(f,'F2')
f,(a,b)=pair([1,1],2.36,.41)
q=['Nominal','Linear','Quadratic','AE','AS3','Plug']
la=['No reads','Linear','Order 2','AE','AS3','Full plug-in']
for ax,metric,title,xlabel,r in [(a,'error','(a)   Branch choice','Sector error (%)',100),(b,'loss','(b)   Achieved cut','Mean score loss  (× 1000)',1000)]:
    start(ax,title);two(ax,la,table('M',10).loc[q,metric]*r,table('M',12).loc[q,metric]*r);ax.set_xlabel(xlabel)
legend(f,a);save(f,'F3')
f,(a,b)=pair([1,1],2.15,.42)
q=['Random','Strength','Score','AE'];la=['Uniform','Strength','Score','Risk']
start(a,'(a)   Same nonlinear predictor')
two(a,la,table('M',10).loc[q,'error']*100,table('M',12).loc[q,'error']*100);a.set_xlabel('Half-budget sector error (%)')
start(b,'(b)   Matched queries')
z=read('summary/serial')
q=['Plug','AS3','AE'];la=['Full plug-in','AS3','AE']
two(b,la,z[z.n==10][q].median()*1000,z[z.n==12][q].median()*1000)
b.set_xlabel('Median CPU time per update (ms)')
legend(f,a);save(f,'F4')
f,(a,b)=pair([1,1],2.21,.38)
for ax,n,c,tag in [(a,14,C,'a'),(b,16,P,'b')]:
    start(ax,'(%s)   %d atoms, %d layouts'%(tag,n,10 if n==14 else 5))
    q=['Nominal','AS3','AE','Plug'];la=['No reads','AS3','AE','Full plug-in']
    u=read('summary/bygraph');u=u[(u.n==n)&u.method.isin(q)]
    for j,k in enumerate(q):
        vec=100*u.loc[u.method==k,'error'].to_numpy()
        ax.scatter(vec,j+np.linspace(-.19,.19,len(vec)),s=14,c=c,alpha=.6,linewidth=0)
        ax.scatter(vec.mean(),j,s=33,marker='D',c=D,edgecolor='white',linewidth=.45,zorder=3)
    ax.set_yticks(range(4),la);ax.invert_yaxis();ax.set_xlabel('Sector error per layout (%)')
    bg(ax)
save(f,'F5')
f,(a,b)=pair([1,1],2.1,.55)
so=table('S',10);sj=table('SJ',10)
for ax,met,ttl,xlab,mul,fmt in [(a,'error','(a)   Stress panel','Sector error (%)',100,'%.2f'),(b,'loss','(b)   Pulse choice','Score loss  (× 1000)',1000,'%.2f')]:
    v=[so.at['Nominal',met],so.at['AE',met],so.at['rawshift',met],so.at['corrected',met],sj.at['AE',met],sj.at['Nominal',met]]
    start(ax,ttl);horiz(ax,['No reads','Base','Translation','Corrected','Joint','Joint, none'],np.array(v)*mul,[G,C,D,P,D,G],fmt)
    ax.set_xlabel(xlab)
save(f,'F6')
f,(a,b)=pair([1,1],2.08,.34)
z=read('summary/budgets')
for ax,n,col,tag in [(a,10,C,'a'),(b,12,P,'b')]:
    v=z[z.n==n];x=v.sites.to_numpy()
    start(ax,'(%s)   %d atoms'%(tag,n))
    ax.fill_between(x,v.lo.to_numpy()*100,v.hi.to_numpy()*100,color=col,alpha=.12,lw=0)
    ax.plot(x,v.error*100,'o-',ms=4,c=col,label='Sector')
    ax.plot(x,v.reversal*100,'s--',ms=4,c=D,label='Reversal')
    ax.axhline(5,c=G,lw=1,ls=':')
    ax.set(xticks=x,xlabel='Sites measured',ylabel='Error (%)',ylim=(0,max(z.reversal)*110));bg(ax)
legend(f,a);save(f,'F7')
f,(a,b)=pair([1,1],2.22,.41)
c=read('summary/clock_contrast');c=c[c.field=='sw']
start(a,'(a)   Drive-sign switches')
for j,(p,lab,col) in enumerate([('M','10–12',C),('L','14–16',P),('S','Stress',D)]):
    v=c[c.panel==p].sort_values('u')
    for t,d in enumerate(v.itertuples()):
        x=2*j+t
        a.plot([x,x],[100*d.early,100*d.transferred],color=col,lw=2)
        a.scatter(x,d.early*100,marker='o',edgecolor=col,c='white',s=28,zorder=3,label='Early' if x==0 else None)
        a.scatter(x,d.transferred*100,marker='s',c=col,s=23,zorder=3,label='Transfer' if x==0 else None)
a.set(xticks=range(6),xticklabels=['M0','M1','L0','L1','S0','S1'],ylabel='Switch rate (%)',xlabel='Panel and gap endpoint',xlim=(-.6,5.6));bg(a);a.set_ylim(bottom=0)
start(b,'(b)   True margin, main panel')
d=read('summary/margin').query("panel=='M'")
for method,c0,mark in [('Linear',G,'o'),('AE',C,'s'),('Plug',D,'^')]:
    t=d[d.method==method].groupby('band').error.mean()
    b.plot(np.arange(3),t*100,marker=mark,color=c0,ms=4,label=method)
b.set(xticks=[0,1,2],xticklabels=['< 0.005','0.005–0.02','≥ 0.02'],ylabel='Sector error (%)',xlabel='Absolute physical gap');bg(b)
b.legend(frameon=False,loc='upper right');legend(f,a)
save(f,'F8')
de=read('summary/gap_decomposition')
f,(a,b)=pair([1,1.05],2.2,.41)
start(a,'(a)   Main-panel gap magnitudes')
z=de[(de.panel=='M')&(de.model=='gold')].sort_values('u')
for i,col,tag in [(0,P,'Sign-dependent'),(1,C,'Common')]:
    v=z[['odd0','odd1'] if i==0 else ['even0','even1']].to_numpy().ravel()
    a.bar(np.array([0,1,2.4,3.4])+(.19 if i else -.19),100*v,.36,color=col,label=tag)
a.set(xticks=[0,1,2.4,3.4],xticklabels=['Early','Transfer','Early','Transfer'],ylabel='Mean magnitude  (× 100)',ylim=(0,5.9))
a.text(.5,5.2,'u = 0',ha='center',color=G);a.text(2.9,5.2,'u = 1',ha='center',color=G)
bg(a)
start(b,'(b)   Switch-rate decomposition')
z=de[de.model=='gold']
x=np.arange(6)
b.bar(x-.19,100*z.oddpart,.36,color=P);b.bar(x+.19,100*z.evenpart,.36,color=C)
b.axhline(0,color=N,lw=.7)
b.set(xticks=x,xticklabels=['M0','M1','L0','L1','S0','S1'],ylabel='Contribution (percentage points)',ylim=(-35,8))
bg(b);legend(f,a)
save(f,'F9')
