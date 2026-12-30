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
from scipy.special import owens_t
cur=read('summary/curve')
x1=read('data/graphs').iloc[0].s
e=read('data/edges').query("s==@x1")
design=read('data/designs').query("s==@x1 and tau==.02 and k==5").set_index("method")
z=np.load('data/nominal_%d.npz'%x1)
Q=z['Q'];grad=z['grad'];ii=np.arange(8)
b=grad[ii,Q[:,:4].argmax(1)]-grad[ii,4+Q[:,4:].argmax(1)]
A=(b**2).sum(-1);A=A/A.sum(1,keepdims=True)
f,(a,c)=pair([1,1.14],2.42,.37)
start(a,'(a)   Sign error at one gap')
p=np.linspace(0,1,501)
for val,col in zip([0,.5,1,2],[N,C,D,P]):
    y=2*owens_t(val,np.sqrt((1-p)/np.maximum(p,1e-30)))
    a.plot(p,100*y,color=col,lw=1.65,label=f'$a={val}$')
a.set(xlim=(0,1),ylim=(-1,52),xlabel='Explained variance fraction $p$',ylabel='Error probability (%)',xticks=[0,.25,.5,.75,1])
bg(a);a.legend(frameon=False,loc='upper right',borderpad=.06,handlelength=1.25,fontsize=7.1)
from matplotlib.colors import LinearSegmentedColormap
start(c,'(b)   Active-gap variance by site')
cm=LinearSegmentedColormap.from_list('cyan',['#eff5f5','#7dc6bb','#006a67','#132d51'])
im=c.imshow(A*100,aspect='auto',cmap=cm,vmin=0,vmax=50)
for j in range(10):
    for i in range(8):
        if A[i,j]>=.1:c.text(j,i,'%d'%round(A[i,j]*100),fontsize=6.9,color='white' if A[i,j]>.26 else N,ha='center',va='center')
lab=[u+s+q for u in 'ZF' for s in 'ET' for q in '+-']
c.set(xticks=range(10),yticks=range(8),yticklabels=lab,xlabel='Site index')
c.tick_params(labelsize=7.45,length=0)
for k in range(10):
    if (int(design.loc['Risk','mask'])>>k)&1:
        c.get_xticklabels()[k].set_color(D);c.get_xticklabels()[k].set_fontweight('bold')
        c.add_patch(Rectangle((k-.44,-.45),.88,7.89,ec=D,lw=.93,fc='none'))
for j in ['left','bottom']:c.spines[j].set_visible(False)
save(f,'F1')
f,ax=pair([1,1],2.31,.24)
bands=read('summary/bands')
for i,(a,n) in enumerate(zip(ax,[10,12])):
    start(a,['(a)   Ten atoms, 50 layouts','(b)   Twelve atoms, 20 layouts'][i])
    a.axhline(5,color=G,lw=1,ls=':')
    v=bands[bands.n==n]
    a.fill_between(v.k,100*v.lo,100*v.hi,color=C,alpha=.12,lw=0)
    for name,key,col,ls,m,lab in [('Random','error',P,'-','s','Random'),('Strength','error',D,'-','^','Strength'),('Risk','error',C,'-','o','Risk'),('Risk','model',N,'--',None,'Linear theory')]:
        u=cur[(cur.n==n)&(cur.tau==.02)&(cur.method==name)]
        a.plot(u.k,100*u[key],ls,c=col,lw=1.5,marker=m,ms=3,label=lab)
    a.set(xlim=(-.28,n+.28),xticks=np.arange(0,n+1,2),ylim=(.6,9.7),yticks=[1,3,5,7,9],xlabel='Sites measured')
    bg(a)
ax[0].set_ylabel('Sector error (%)')
f.legend(*ax[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.505,-.22),ncol=4,frameon=False)
save(f,'F2')
f,(a,c)=pair([1,1],2.39,.42)
start(a,'(a)   Three decision errors')
z1=cur.query("n==10 and tau==.02 and method=='Risk'")
for label,key,col,m in [('Sector','error',C,'o'),('Switch','sw_err',D,'s'),('Pulse index','peak_err',P,'^')]:
    a.plot(z1.k,z1[key]*100,color=col,marker=m,lw=1.45,ms=3,label=label)
a.axhline(5,color=G,ls=':',lw=.9)
a.set(xlabel='Sites measured',ylabel='Observed error (%)',xticks=np.arange(0,11,2),ylim=(0,20))
bg(a)
a.legend(loc='lower center',bbox_to_anchor=(.5,-.4),ncol=3,frameon=False,columnspacing=.8,handlelength=1.2,handletextpad=.45)
start(c,'(b)   Same sites, fresh shifts')
sec=read('summary/secondary')
names=['None','Random','Strength','Gap','Risk','All']
x=np.arange(len(names))
for key,m,col,lab in [('linear','o',P,'Linear scores'),('plug','s',C,'Full propagation')]:
    t=sec[sec.estimator==key].fillna({'method':'None'}).set_index('method')
    c.scatter(100*t.loc[names].error,x,s=22,color=col,marker=m,label=lab,zorder=3)
c.set(yticks=x,yticklabels=['No sites','Random','Strength','Gap','Risk','All sites'],xlabel='Sector error (%)',xlim=(1.15,7.1),ylim=(5.65,-.65))
c.axvline(5,color=G,ls=':',lw=.9);bg(c)
c.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,-.4),ncol=2,handlelength=1.,columnspacing=.7,handletextpad=.4)
save(f,'F3')
if Path('summary/twins.csv').exists():
    f,(a,c)=pair([1,1],2.4,.42)
    start(a,'(a)   Fresh layouts at half budget')
    h=read('summary/hold_methods')
    names=['Random','Strength','Score','Gap','Risk']
    for i,n in enumerate([10,12]):
        v=h[(h.n==n)&(h.estimator=='plug')].set_index('method')
        a.barh(np.arange(len(names))-.18+.36*i,100*v.loc[names].error,height=.34,color=[C,P][i],label='%d atoms'%n)
    a.set(yticks=range(len(names)),yticklabels=names,xlabel='Sector error (%)');a.invert_yaxis()
    a.set_axisbelow(True);a.grid(axis='x',lw=.6,color=light)
    a.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,-.39),handlelength=1.15)
    start(c,'(b)   Conditional ambiguity')
    y=read('summary/twins').sort_values(['n','k']).reset_index()
    for i,t in y.iterrows():
        c.plot([100*t.lower,100*t.D],[i,i],'-',lw=3.7,color='#8db4c5',solid_capstyle='round',label='Bayes interval' if i==0 else '')
    c.scatter(y.plugin*100,np.arange(4),s=21,marker='D',color=D,label='Plug-in',zorder=3)
    c.axvline(5,color=G,ls=':',lw=.9)
    c.set(yticks=range(4),yticklabels=['%d of %d'%(r.k,r.n) for r in y.itertuples()],xlabel='Sector error (%)',ylim=(3.55,-.55),xlim=(0,100*max(.063,y.D.max())+.7))
    c.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,-.39),ncol=2,handlelength=1.35,columnspacing=.8)
    save(f,'F4')
