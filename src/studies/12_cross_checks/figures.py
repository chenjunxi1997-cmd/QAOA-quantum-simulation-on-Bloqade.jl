from verify import read
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np,pandas as pd
from pathlib import Path
C='#00756f';D='#bb481e';N='#162f50';G='#52677c';P='#695688';light='#dce6ea';pale='#e6f4f3'
plt.rcParams.update({'font.size':8.1,'axes.labelsize':8.2,'axes.titlesize':8.6,'axes.titleweight':'bold',
'text.color':N,'axes.edgecolor':G,'axes.labelcolor':N,'xtick.color':G,'ytick.color':G,'axes.linewidth':.62,
'axes.spines.top':False,'axes.spines.right':False,'xtick.major.size':2.8,'ytick.major.size':2.8,'legend.fontsize':7.6,
'pdf.fonttype':42,'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','axes.titlepad':6})
Path('fig').mkdir(exist_ok=True)
def save(f,name):
    for a in f.axes:
        for collection in a.collections:
            if isinstance(collection,matplotlib.collections.PathCollection):
                xy=collection.get_offsets()
                if len(xy):
                    for vals,lim in zip(xy.T,(a.get_xlim(),a.get_ylim())):
                        assert min(lim)<=min(vals)<=max(vals)<=max(lim),(name,lim,min(vals),max(vals))
    f.savefig('fig/'+name+'.pdf',bbox_inches='tight',pad_inches=.05,metadata={'CreationDate':None})
    plt.close(f)
def start(a,label):a.set_title(label,loc='left')
def bg(a):a.set_axisbelow(True);a.grid(axis='y',color=light,lw=.5)
def three(w=[1,1,1],ht=2.1,sep=.44):
    f,ax=plt.subplots(1,3,figsize=(7.1,ht),gridspec_kw={'wspace':sep,'width_ratios':w})
    return f,*ax
s=9101000
V=read(10,'scores').query('s==@s and p==3')
f,a,b,c=three([1.13,1,1],ht=2.22,sep=.36)
start(a,'(a)   Pulse timing')
a.set(xlim=(0,3.22),ylim=(0,3.1),xticks=[0,1,2,3],xlabel=r'Elapsed time ($\mu$s)',yticks=[])
a.spines['left'].set_visible(False)
for base,alpha,lab in [(2.24,0,'Early finish'),(.98,1,'Time transfer')]:
    a.text(0,base+.34,lab,fontsize=7.6)
    t=0
    for j,d in enumerate([.1,.5,.15,.25+1.5*alpha,.21,.25,.21]):
        co=(P if j==0 else C if j==2 else D if j%2==0 else '#bbcbd6')
        a.add_patch(Rectangle((t,base-.17),d,.34,fc=co,ec='none'))
        if j==3 and alpha:a.add_patch(Rectangle((t+.25,base-.17),1.5,.34,fc='#d8e6ed',ec=G,hatch='////',lw=.25))
        t+=d
    a.text(.35,base-.43,r'$x$',ha='center')
    a.text(.875+.75*alpha,base-.43,r'$\gamma_2$',ha='center')
for j,ax in enumerate([b,c]):
    for q,col,mark,lab in [(0,C,'o','+'),(4,D,'s','−')]:
        v=V[(V.a==j)&(V.q==q)]
        x=v.k/4;ax.plot(x,v.Q,marker=mark,ms=3.5,lw=1.35,c=col,label=lab)
        i=v.Q.idxmax();ax.scatter(x[i],v.Q[i],s=56,edgecolor=col,facecolor='none',lw=1)
    ax.axvspan(.16,1.125,facecolor=pale,zorder=-1);ax.set_xlim(.16,2.1);ax.set_ylim(.362,.668)
    ax.set_xticks([.25,1,2],['0.25','1','2']);ax.set_yticks([.4,.5,.6])
    start(ax,['(b)   Early finish','(c)   Time transfer'][j])
    ax.set_xlabel(r'First interval $x$ ($\mu$s)');ax.set_ylabel(r'Score $Q$' if not j else '',labelpad=1)
    if j:ax.legend(frameon=False,loc='lower right',ncol=2,handlelength=1.2,handletextpad=.3,columnspacing=.8,borderpad=.15,title='Later drive',title_fontsize=7.6)
save(f,'F1')
t=read(11,'timing')
f,ax=plt.subplots(1,4,figsize=(7.1,1.96),gridspec_kw={'wspace':.23})
for i,(ta,j) in enumerate([('p3',0),('p3',1),('1',0),('1',1)]):
    a=ax[i];u=t[t['tail']==ta];x=u['absA'+str(j)];y=u['absH'+str(j)]
    start(a,['(a)  3, early','(b)  3, transfer','(c)  5, early','(d)  5, transfer'][i])
    a.fill_between([0,.09],[0,.09],[.09,.09],color='#fff1e9')
    a.plot([0,.09],[0,.09],c=G,lw=.7)
    for col,ms,filt in [(C,'o',y<x),(D,'^',y>x)]:
        a.scatter(x[filt],y[filt],s=10,marker=ms,c=col,edgecolor='white',linewidth=.17,alpha=.84)
    a.text(.97,.92,str(sum(y>x))+'/60',ha='right',va='top',color=D,transform=a.transAxes,fontweight='bold',fontsize=8)
    a.set(xlim=(-.0035,.147),ylim=(-.003,.09),xticks=[0,.06,.12],yticks=[0,.04,.08],xlabel=r'Bias $|A|$')
    a.set_xticklabels(['0','.06','.12'])
    if i==0:a.set_ylabel(r'Response $|H|$');a.set_yticklabels(['0','.04','.08'])
    else:a.tick_params(labelleft=False)
save(f,'F2')
f,a,b,c=three([1.09,1,1],2.08,.46)
start(a,'(a)   Tail sequence')
for base,p,u,lab in [(3.1,5,0,'3 layers  /  u = 0'),(2.2,5,.5,'Intermediate  /  u = 0.5'),(1.3,5,1,'5 layers  /  u = 1'),(.4,4,0,'4 layers  /  separate')]:
    a.text(0,base+.24,lab,fontsize=7.4)
    d=0
    for gap in ([u/12,.25-u/6,u/12,0] if p==5 else [.125,.125,0]):
        w=.42/(p-1)
        for dur,cc in [(w,C),(gap,'#bacbd6')]:
            a.add_patch(Rectangle((d,base-.15),dur,.3,fc=cc,ec='none'));d+=dur
a.set(xlim=(0,.67),ylim=(0,3.7),xticks=[0,.335,.67],xticklabels=['0','.335','.67'],xlabel=r'Tail time ($\mu$s)',yticks=[])
a.spines['left'].set_visible(False)
start(b,'(b)   Move the gaps')
x=np.arange(5)/4;vals=t.pivot(index='s',columns='tail',values='B')[['0','0.25','0.5','0.75','1']].values
for v in vals:b.plot(x,v,lw=.48,color='#739bad',alpha=.3)
b.plot(x,vals.mean(0),'-o',color=C,lw=1.8,ms=4)
b.set(xticks=x,xticklabels=['0','.25','.5','.75','1'],xlabel=r'Fraction $u$',ylabel=r'Contrast $B$')
ci=read(11,'intervals').set_index('name')
start(c,'(c)   Uniform spacing')
for j,(key,label) in enumerate(zip(['p3','p4','1'],['p3_B','p4_B','1_B'])):
    v=t[t['tail']==key].B;iv=ci.loc[label]
    c.scatter(j+np.random.default_rng(j).uniform(-.165,.165,len(v)),v,s=8,alpha=.52,c='#7194aa',lw=0)
    c.errorbar(j,iv['mean'],yerr=[[iv['mean']-iv.lo],[iv.hi-iv['mean']]],fmt='D',ms=4,capsize=4,lw=1.6,color=N)
c.set(xticks=[0,1,2],xticklabels=['3','4','5'],xlabel='Layers',xlim=(-.5,2.5))
for ax in [b,c]:
    ax.axhline(0,color=N,lw=.72);ax.set(ylim=(-.082,.182),yticks=[-.05,0,.05,.1,.15],yticklabels=['−.05','0','.05','.10','.15']);bg(ax)
save(f,'F3')
f,a,b,c=three([1,1,1],2.15,.42)
start(a,'(a)   First mixer')
for ts,ys,col,ls,lab in [([0,0,150,150,200],[0,1,1,0,0],G,':','Rectangle'),([0,50,100,150,200],[0,1,1,0,0],P,'--','Original slot'),([0,50,150,200],[0,1,1,0],C,'-','Restored'),([0,50,150,200],[0,2/3,2/3,0],D,'-.','Reduced')]:
    a.plot(ts,ys,color=col,ls=ls,lw=1.45,label=lab)
a.set(xlim=(-6,206),ylim=(-.04,1.87),xticks=[0,100,200],yticks=[0,.5,1],ylabel=r'$\Omega/\Omega_{\rm max}$',xlabel='Time (ns)')
a.legend(frameon=False,loc='upper left',borderpad=0,handlelength=2.3,fontsize=7.2,labelspacing=.19)
df=read(11,'factorial').query("tail=='p3'").groupby(['s','model'])[['peak','loss']].mean().reset_index()
for ax,key,title,lab in [(b,'peak','(b)   Grid optimum','Mean peak score'),(c,'loss','(c)   Pulse reuse','Mean loss')]:
    v=df.pivot(index='s',columns='model',values=key);start(ax,title);bg(ax)
    for pair,name,col,off in [(['prep','area'],'Restored prep.',C,.01),(['low','mix'],'Reduced prep.',D,-.01)]:
        m=v[pair].mean().values
        ax.plot(np.arange(2)+off,m,marker='o' if col==C else 's',label=name,c=col,lw=1.65,ms=4.2)
        for j,q in enumerate(m):
            if key=='loss':
                ax.text(j+off+(.07 if j else -.07),q+(.003 if j==0 else -.002),f'{q:.3f}',c=col,ha='left' if j else 'right',va='center',fontsize=7.2)
            else:
                ax.text(j+off,q+(.005 if col==C else -.0055),f'{q:.3f}',c=col,ha='center',va='bottom' if col==C else 'top',fontsize=7.2)
    ax.set_xticks([0,1],['Reduced','Restored']);ax.set_xlabel('Mixer area');ax.set_ylabel(lab,labelpad=1);ax.set_xlim(-.29,1.29)
b.set_ylim(.429,.598);c.set_ylim(-.024,.151);c.set_xlim(-.52,1.52)
b.legend(loc='lower left',frameon=False,borderpad=0,handlelength=1.3,fontsize=7.2)
save(f,'F4')
f,a,b,c=three([.9,1,1.05],2.20,.53)
start(a,'(a)   Embedded ring')
A=read(9,'sites').query('s==@s and d==0')
r=A[['x','y','z']].to_numpy();r-=r.mean(0)
ed=read(9,'edges').query('s==@s')
_,_,u=np.linalg.svd(r,full_matrices=False)
X,Y,Z=(r@u.T).T
for z in ed.itertuples():
    if z.w>0:a.plot(X[[z.i,z.j]],Y[[z.i,z.j]],lw=.5+z.w*1.6,c=G)
    elif z.J>.01:a.plot(X[[z.i,z.j]],Y[[z.i,z.j]],lw=.82,c=D,ls=(0,(2,2)),zorder=0)
a.scatter(X,Y,c=Z,cmap='viridis',s=65,edgecolor='white',linewidth=.65,zorder=4)
a.set_aspect('equal',adjustable='datalim');a.margins(.12)
a.set_xlabel(r'First axis ($\mu$m)');a.set_ylabel(r'Second axis ($\mu$m)',labelpad=0)
start(b,'(b)   Gap increments')
m=read(9,'evaluated').query("panel=='primary'")
for k,col,lab,mk in [(1,C,'Ring','o'),(2,D,'2-tree','^')]:
    v=m[m.f==k]
    b.scatter((v.G-v.G0)*1000,(v.local-v.local0)*1000,s=4.8,c=col,alpha=.38,lw=0,marker=mk,label=lab)
b.plot([-45,72],[-45,72],lw=.95,c=N,ls='--')
b.set(xlabel=r'True $\delta G$  ($10^{-3}$)',ylabel=r'Local $\delta g$  ($10^{-3}$)',xlim=(-45,72),ylim=(-45,72),xticks=[-40,0,40],yticks=[-40,0,40,60])
b.legend(frameon=False,loc='upper left',handletextpad=.1,markerscale=2.3,borderpad=0)
start(c,'(c)   Gain over reuse')
g=read(9,'clean_graph')
for i,col in enumerate((C,D)):
    for j,n in enumerate([10,12]):
        v=g[(g.f==i+1)&(g.n==n)].gain.values*1000
        c.scatter(i*2.35+j+np.linspace(-.19,.19,len(v)),v,s=13,marker='o' if i==0 else '^',c=col,lw=0)
        c.plot([i*2.35+j-.28,i*2.35+j+.28],[v.mean()]*2,lw=1.5,c=N)
c.axhline(0,color=G,ls='--',lw=.8);c.set_ylabel(r'MAE reduction  ($10^{-3}$)',labelpad=1)
c.set_xticks([0,1,2.35,3.35],['10','12','10','12'])
for j,title in enumerate(['Ring','2-tree']):c.text(.5+2.35*j,-.225,title,ha='center',color=[C,D][j],transform=c.get_xaxis_transform())
c.set_xlim(-.48,3.83);bg(c)
print('f5, local range',1000*(m.local-m.local0).min(),1000*(m.local-m.local0).max())
save(f,'F5')
f,a,b,c=three([1.13,1,1],2.15,.42)
start(a,'(a)   Calls per graph')
for j,name in enumerate(['Four arms','Screen','Free','Half runs']):
    a.barh(j,16,color=P,height=.49)
    for k in range([4,2,2,4][j]):
        w=32 if j==3 else 64
        a.barh(j,w,left=16+w*k,color=C if k%2==0 else '#85c5b9',height=.49)
    a.text(3,j-.35,name,va='bottom',ha='left',fontsize=7.6)
a.set(xlim=(0,280),ylim=(3.55,-1),yticks=[],xlabel='Objective evaluations',xticks=[0,144,272])
a.spines['left'].set_visible(False)
for ax,k,title in [(b,11,'(b)   Matched panel'),(c,12,'(c)   Cubic follow-up')]:
    v=read(k,'optimization');start(ax,title);bg(ax)
    for j,key in enumerate(['ideal3','device3','ideal5']):
        t=v[v.regime==key].loss_screen.to_numpy()*100;h=t[t>1.e-9]
        ax.scatter(j+np.linspace(-.11,.11,len(h)) if len(h)>1 else np.full(len(h),j),h,s=21,color=D,marker='o',lw=0)
        ax.text(j,-.53,str(len(t)-len(h)),fontsize=8,ha='center',color=C)
    ax.axhline(.5,ls='--',color=N,lw=1);ax.axhline(0,color=G,lw=.8)
    ax.set_ylim(-.69,4.35);ax.set_xlim(-.5,2.5)
    ax.set_xticks([0,1,2],['3','3R','5']);ax.set_xlabel('Schedule');ax.set_yticks(range(5))
b.set_ylabel('Loss in r (pp)',labelpad=1)
save(f,'F6')
