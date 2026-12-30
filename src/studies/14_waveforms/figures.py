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
c=read('summary/contrasts').query("case in ['LJ','SJ']").groupby('s').mean(numeric_only=True)
f,(a,b)=pair([1.25,1],2.42,.37)
start(a,'(a)   Same area, different waveforms')
for i,name in enumerate(['F','Z','P','T']):
    t=.05 if name=='P' else 0
    u=int(name=='F')
    intervals=[u/12,.25-u/6,u/12,0] if name in 'ZF' else [.25,0]
    x=np.linspace(0,.87,1741);y=np.zeros_like(x)
    for gap in intervals:
        dur=.155 if name in 'ZF' else .26
        y+=np.clip(np.minimum(x-t,t+dur-x)/.05,0,1)
        t+=dur+gap
    col=[C,N,D,P][i]
    a.fill_between(x[:round(t*2000)+1] if name=='T' else x,i,(i+.64*y)[:round(t*2000)+1] if name=='T' else i+.64*y,fc=col,alpha=.16)
    a.plot(x[x<=(.77001 if name=='T' else .87)],(i+.64*y)[x<=(.77001 if name=='T' else .87)],color=col,lw=1.2)
a.set(xlim=(0,.87),ylim=(-.18,3.98),yticks=np.arange(4)+.32,yticklabels=['F','Z','P','T'],xticks=[0,.25,.5,.75,.87],xlabel=r'Tail time ($\mu$s)')
a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0)
start(b,'(b)   Paired sign contrast')
for k in c[['T','P','Z','F']].values:b.plot(range(4),k,color=G,lw=.6,alpha=.32)
b.plot(range(4),c[['T','P','Z','F']].mean(),c=C,marker='o',ms=4.5,lw=2)
b.axhline(0,color=G,lw=.65)
b.set(xticks=range(4),xticklabels=list('TPZF'),ylabel='Contrast $B$',xlabel='Tail waveform',xlim=(-.12,3.12))
bg(b);save(f,'F1')
f,(a,b)=pair([1,1.1],2.42,.45)
start(a,'(a)   Errors in nominal predictions')
v=read('summary/transfer').query('n==10')
v=v.groupby(['s','case']).mae.mean().unstack()
for j,case in enumerate(['LD','LA','LP','LJ']):
    y=v[case].values*1e3
    a.scatter(j+np.linspace(-.15,.15,len(y)),np.sort(y),s=11,alpha=.68,zorder=3,color=[G,P,D,C][j])
    a.plot([j-.28,j+.28],[y.mean()]*2,c=N,lw=1.6)
a.set(xticks=range(4),xticklabels=['Detuning','Drive','Position','Joint'],ylabel=r'Mean absolute error ($10^{-3}$)',ylim=(0,1.12*1e3*v.max().max()))
a.tick_params(axis='x',labelsize=7.6);bg(a)
start(b,'(b)   Two fresh shifts per graph')
v=read('summary/fresh').groupby(['s','kind']).mae.mean().unstack()*1e3
for _,d in v.iterrows():
    b.plot([0,1],[d.frozen,d.retuned],lw=1,marker='o',ms=3,c=C if d.frozen>d.retuned else D,alpha=.69)
b.plot([0,1],[v.frozen.mean(),v.retuned.mean()],color=N,marker='D',ms=5,lw=2.3)
b.set(xticks=[0,1],xticklabels=['Frozen','Retuned'],xlim=(-.24,1.24),ylabel=r'Mean score drift ($10^{-3}$)')
bg(b);save(f,'F2')
f,(a,b)=pair([1.15,1],2.42,.51)
start(a,'(a)   Time for 17 gap settings')
u=read('summary/bench').set_index('mode')
model=['C4','C7','adaptive','M8','direct']
labels=['C4','C7','Adaptive','M8','Direct']
x=np.arange(5)
bcs=[D,P,C,N,G]
a.barh(x,u.loc[model].cpu,color=bcs,height=.58)
for i,n in enumerate(model):
    a.text(u.loc[n].cpu+.035,i,'%.3f'%u.loc[n].cpu,ha='left',va='center',fontsize=8)
a.set(yticks=x,yticklabels=labels,xlabel='Mean CPU time per graph (s)',xlim=(0,2.0));a.invert_yaxis()
a.set_axisbelow(True);a.grid(axis='x',lw=.5,color=light)
start(b,'(b)   Largest score error')
v=read('summary/bench_graph')
b.axhline(.0001,color=D,ls='--',lw=1)
for j,t in enumerate(model[:-1]):
    y=np.sort(v[v['mode']==t].mx)
    b.scatter(j+np.linspace(-.14,.14,len(y)),y,c=bcs[j],s=13,alpha=.80,zorder=3)
b.set(xticks=x[:-1],xticklabels=labels[:-1],yscale='log',ylim=(2e-8,6e-4),xlim=(-.35,3.35),ylabel='Maximum absolute error')
bg(b)
save(f,'F3')
if Path('summary/large.csv').exists():
    f,(a,b)=pair([1.15,1],2.38,.46)
    start(a,'(a)   Fixed candidate, both signs')
    z=read('summary/large').query('k==3')
    for j,key,col,mk,lab in [(0,'error',C,'o','Error'),(1,'radius',P,'s','Bound')]:
        v=z.groupby('n')[key].max()
        a.semilogy(v.index,v.values,c=col,marker=mk,lw=1.5,ms=4,label=lab)
    a.set(xticks=[16,18,20],xlabel='Number of atoms',ylabel='Maximum over four scores')
    a.legend(frameon=False,loc='center left',ncol=2,handlelength=1.3,columnspacing=1.0);bg(a)
    start(b,'(b)   Full-duration sector gaps')
    w=read('summary/large_sectors').sort_values(['n','end'],ascending=[True,False])
    for j,col,lab in [(0,C,'Positive drive'),(1,D,'Negative drive')]:
        b.bar(np.arange(4)-.19+.38*j,w[['gplus','gminus'][j]],width=.36,color=col,label=lab)
    b.axhline(0,color=N,lw=.7)
    b.set(xticks=range(4),xticklabels=[f'{v.n} / {v.end}' for v in w.itertuples()],ylabel='Short minus long',xlabel='Atoms / endpoint')
    b.legend(loc='lower center',bbox_to_anchor=(.50,-.43),frameon=False,ncol=2,handlelength=1.1,columnspacing=1.0)
    bg(b);save(f,'F4')
