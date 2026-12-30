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
f,(a,b)=pair([1,1.43],2.20,.43)
start(a,'(a)   Matched time allocation')
for base,u,lab in [(2.3,0,'Three layers   /   u = 0'),(1.38,.5,'Midpoint   /   u = 0.5'),(.46,1,'Five layers   /   u = 1')]:
    a.text(0,base+.24,lab,fontsize=8)
    d=0
    for gap in [u/12,.25-u/6,u/12,0]:
        for dur,cc in [(.105,C),(gap,'#bacbd6')]:
            a.add_patch(Rectangle((d,base-.16),dur,.32,fc=cc,ec='none'));d+=dur
a.set(xlim=(0,.67),ylim=(0,2.95),xticks=[0,.335,.67],xticklabels=['0','.335','.67'],xlabel=r'Tail time ($\mu$s)',yticks=[])
a.spines['left'].set_visible(False)
start(b,'(b)   A change of sector at fixed time')
p=read('data/response');ref=read('data/ref')
s=131250008
u=np.linspace(0,1,1001)
def example(s):
    v=p[(p.s==s)&(p.a==1)&(p.center==.5)].sort_values(['q','k'])
    y=(v[['c'+str(i) for i in range(9)]].values@np.vander(u-.5,9,increasing=True).T).reshape(2,8,-1)
    w=ref[(ref.s==s)&(ref.a==1)].sort_values(['q','k','u']).truth.values.reshape(2,8,-1)
    G=lambda q:q[:,:4].max(1)-q[:,4:].max(1)
    return y,G(y),G(w)
y,m,t=example(s)
b.axhline(0,color=G,lw=.65)
b.plot(u,1000*m[0],color=N,lw=1.6,label='Midpoint, order 8')
b.scatter(np.arange(9)/8,1000*t[0],s=17,c='white',edgecolor=N,lw=1,zorder=4,label='Full propagation')
b.fill_between(u,0,1000*m[0],where=m[0]<0,interpolate=True,color='#ffddc6')
b.fill_between(u,0,1000*m[0],where=m[0]>=0,interpolate=True,color=pale)
b.set(xlabel=r'Gap parameter $u$',ylabel=r'Positive-drive gap  ($10^{-3}$)',xlim=(-.02,1.02),ylim=(-2.45,5.75),xticks=[0,.25,.5,.75,1],yticks=[-2,0,2,4]);b.legend(frameon=False,loc='upper left',borderpad=.1);bg(b)
save(f,'F1')
f,(a,b)=pair([1,1.15],2.33,.38)
start(a,'(a)   Predicting the endpoint')
v=read('summary/metrics').query("panel=='M'").set_index('model')
for name,col,mk,lab in [('E',D,'s','From 0'),('M',C,'o','From 0.5')]:
    a.semilogy(range(9),v.loc[[name+str(k) for k in range(9)]].mae,'-',marker=mk,c=col,lw=1.5,ms=4,label=lab)
a.set(xlabel='Expansion order',ylabel='Mean absolute error',xticks=[0,2,4,6,8],ylim=(1.8e-8,.048));a.yaxis.set_major_locator(FixedLocator([1e-2,1e-4,1e-6,1e-8]))
a.legend(frameon=False,loc='lower left',borderpad=.12);bg(a)
start(b,'(b)   Same number of tail actions')
z=read('summary/sweep').query("panel=='M'")
for key,col,mk,lab in [('M8',C,'o','Midpoint, order 8'),('cheb7',P,'s','7-node interpolation')]:
    t=z[(z.model==key)&(z.u!=.5)]
    for h in [t[t.u<.5],t[t.u>.5]]:b.semilogy(h.u,h.mae,'-',marker=mk,c=col,lw=1.4,ms=4,label=lab if h.u.min()==0 else None)
b.set(xticks=[0,.25,.5,.75,1],xlabel=r'Gap parameter $u$',ylabel='Mean absolute error',ylim=(6e-14,4e-7),xlim=(-.03,1.03))
b.yaxis.set_major_locator(FixedLocator([1e-7,1e-9,1e-11,1e-13]))
b.legend(loc='lower center',bbox_to_anchor=(.50,-.405),frameon=False,borderpad=.05,ncol=2,columnspacing=.85,handlelength=1.5,handletextpad=.4);bg(b)
save(f,'F2')
f,(a,b)=pair([1.13,1],2.27,.45)
start(a,'(a)   Candidate error and bounds')
z=read('summary/candidates').query("panel=='M' and model=='M8'")
for k,col,ls,lab in [('spectral',G,':','Spectral'),('uniform',P,'--','Uniform'),('defect',D,'-.','Gap defects'),('err',C,'-','Error')]:
    a.semilogx(np.sort(z[k]),np.arange(1,len(z)+1)/len(z),ls,c=col,lw=1.55,label=lab)
a.set(xlabel='Absolute error or upper bound',ylabel='Cumulative fraction',ylim=(-.02,1.04),xticks=[1e-11,1e-8,1e-5,1e-2])
a.legend(frameon=False,loc='upper left',borderpad=.12);bg(a)
start(b,'(b)   Decisions with separated intervals')
t=read('summary/coverage').query("panel=='M'").set_index('model').loc[['E4','E8','M4','M8']]
for j,(k,col,n,lab) in enumerate([('index',P,320,'Best pulse'),('switches',C,160,'Switch')]):
    b.bar(np.arange(4)+.34*(j-.5),t[k]/n*100,width=.32,color=col,label=lab)
b.set_xticks(np.arange(4),['E4','E8','M4','M8'])
b.set(xlabel='Center and order',ylabel='Certified fraction (%)',ylim=(0,127),yticks=[0,25,50,75,100]);bg(b)
b.legend(ncol=2,loc='upper left',frameon=False,handlelength=1.1,columnspacing=1.1,borderpad=.1)
save(f,'F3')
f,(a,b)=pair([1.5,1],2.27,.36)
start(a,'(a)   Repeated changes of switch status')
z=read('summary/segments')
seq=read('summary/continuous').query('changes_lower>=2').sort_values(['changes_lower','s'],ascending=[False,True])
for i,v in enumerate(seq.itertuples()):
    for seg in z[(z.s==v.s)&(z.a==v.a)].itertuples():
        a.barh(i,seg.end-seg.start,left=seg.start,height=.70,color={1:C,0:'white',-1:D}[seg.label],lw=0)
a.set(ylim=(len(seq)-.5,-.5),xlim=(0,1),xticks=[0,.25,.5,.75,1],xlabel='Gap parameter $u$')
a.set_yticks(range(len(seq)),[str(v.s)+'  '+('T' if v.a else 'E') for v in seq.itertuples()],fontsize=7.1)
a.spines['left'].set_visible(False);a.tick_params(axis='y',length=0)
start(b,'(b)   Active first interval')
b.plot(u,(y[0,:4].argmax(0)+1)/4,c=C,lw=1.8,label='Short')
b.plot(u,(y[0,4:].argmax(0)+5)/4,c=N,lw=1.8,label='Long')
for l in read('summary/roots').query('s==131250008').itertuples():
    b.axvline((l.start+l.end)/2,color=D,lw=1,ls='--')
b.set(xticks=[0,.25,.5,.75,1],xlim=(0,1),xlabel='Gap parameter $u$',ylabel=r'Duration ($\mu$s)',ylim=(0,2.19),yticks=[0,.5,1,1.5,2])
b.legend(frameon=False,loc='center',bbox_to_anchor=(.49,.56),borderpad=.12);bg(b)
save(f,'F4')

