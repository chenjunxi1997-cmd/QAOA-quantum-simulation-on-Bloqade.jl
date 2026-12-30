from audit import read
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np,pandas as pd
from pathlib import Path
C='#00756f';D='#ba4925';N='#182f4b';G='#5e7086';P='#643e8c';light='#e0e9ed'
plt.rcParams.update({'font.size':8.6,'axes.labelsize':8.6,'axes.titlesize':9.2,'axes.titleweight':'bold',
'text.color':N,'axes.edgecolor':G,'axes.labelcolor':N,'xtick.color':N,'ytick.color':N,'axes.linewidth':.62,
'axes.spines.top':False,'axes.spines.right':False,'xtick.major.size':2.8,'ytick.major.size':2.8,'legend.fontsize':8.1,
'pdf.fonttype':42,'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','axes.titlepad':7})
def save(f,name):
    f.savefig('fig/'+name+'.pdf',bbox_inches='tight',pad_inches=.05,metadata={'CreationDate':None})
    plt.close(f)
def start(a,label):a.set_title(label,loc='left')
def bg(a):
    a.grid(axis='y',color=light,lw=.55);a.set_axisbelow(True)
s=9101000
A=read(9,'sites').query('s==@s and d==0')
r=A[['x','y','z']].to_numpy();r-=r.mean(0)
ed=read(9,'edges').query('s==@s')
V=pd.read_csv('derived/main/scores.csv')
sel=V[(V.s==s)&(V.p==3)]
f,axs=plt.subplots(1,3,figsize=(6.92,1.98),gridspec_kw={'wspace':.39,'width_ratios':[.94,1,1]})
ax=axs[0];ax.set_aspect('equal');ax.axis('off')
_,_,u=np.linalg.svd(r,full_matrices=False)
r=r@u.T
X,Y=r[:,0],r[:,1];Z=r[:,2]
for a in ed.itertuples():
    if a.w>0:ax.plot(X[[a.i,a.j]],Y[[a.i,a.j]],lw=.5+a.w*1.6,c=G)
    elif a.J>.01:ax.plot(X[[a.i,a.j]],Y[[a.i,a.j]],lw=.75,c=D,ls=(0,(2,2)),zorder=0)
ax.scatter(X,Y,c=Z,cmap='viridis',s=63,edgecolor='white',linewidth=.65,zorder=4)
ax.margins(.13)
start(ax,'(a)   3D layout')
for a,ax in enumerate(axs[1:]):
    for q,c,m in [(0,C,'o'),(4,D,'s')]:
        v=sel[(sel.a==a)&(sel.q==q)]
        x=v.k/4
        ax.plot(x,v.Q,marker=m,ms=3.5,lw=1.35,c=c,label=('$0$' if q==0 else r'$\pi$'))
        i=v.Q.idxmax();ax.scatter(x[i],v.Q[i],s=49,edgecolor=c,facecolor='none',lw=1.0)
    ax.axvspan(.16,1.125,facecolor='#eaf4f5',zorder=-1);ax.set_xlim(.16,2.1);ax.set_ylim(.355,.654)
    ax.set_xticks([.25,1,2],['0.25','1','2']);ax.set_yticks([.4,.5,.6])
    start(ax,['(b)   Early finish','(c)   Fixed duration'][a])
    ax.set_xlabel(r'$x$ ($\mu$s)');ax.set_ylabel(r'$Q$' if not a else '',labelpad=0)
    if a:ax.legend(frameon=False,loc='lower right',ncol=2,handlelength=1.25,handletextpad=.3,columnspacing=.8,borderpad=.15,title='Mixer phase',title_fontsize=7.6)
save(f,'F1')
b=pd.read_csv('derived/main/clock.csv');b=b[b.j==4]
f,ax=plt.subplots(1,2,figsize=(6.92,2.36),gridspec_kw={'wspace':.35})
for i,p in enumerate([3,5]):
    a=ax[i];v=b[b.p==p]
    a.axvline(0,color=N,lw=.8);a.set_yticks(range(4),['Cactus','Ladder','Ring','2-tree'])
    for j in range(4):
        t=v[v.fam==j+1].B.values
        r=np.random.default_rng(42).uniform(-.165,.165,len(t))
        a.scatter(t,j+r,facecolor=[C if x>0 else D for x in t],s=13,alpha=.84,linewidth=0)
        a.scatter(t.mean(),j+.29,marker='D',c=N,s=17)
    a.set_ylim(3.55,-.4);a.set_xlim(-.075,.18);a.set_xticks([-.05,0,.05,.1,.15])
    a.set_xlabel('Clock contrast $B$')
    start(a,['(a)   Three layers','(b)   Five layers'][i])
    a.grid(axis='x',color=light,lw=.5);a.set_axisbelow(True)
save(f,'F2')
f,ax=plt.subplots(1,2,figsize=(6.92,2.42),gridspec_kw={'wspace':.35,'width_ratios':[1.15,1]})
c=read(9,'evaluated').query('n<=12')
for j,(color,title) in enumerate([(C,'Ring'),(D,'2-tree')]):
    d=c[c.f==j+1]
    ax[0].scatter((d.G-d.G0)*1000,(d.local-d.local0)*1000,color=color,alpha=.28,s=5,linewidths=0)
ax[0].plot([-55,55],[-55,55],c=N,linestyle='--',lw=.8)
ax[0].set_xlabel(r'True increment  $10^3\,\delta G$');ax[0].set_ylabel(r'Local increment  $10^3\,\delta g$')
start(ax[0],'(a)   Changes in branch gap')
a=ax[1];t=read(9,'clean_graph')
for i,g in enumerate([1,2]):
    for j,n in enumerate([10,12]):
        v=t[(t.f==g)&(t.n==n)].gain.to_numpy()*1e3
        a.scatter(i*2+j+np.linspace(-.19,.19,len(v)),v,color=[C,D][i],s=17,edgecolor='white',linewidth=.35)
        a.plot([i*2+j-.25,i*2+j+.25],[v.mean()]*2,lw=1.45,c=N)
a.axhline(0,c=G,ls='--',lw=.9);a.set_ylabel('MAE reduction  (×10⁻³)');a.set_xticks([0,1,2,3],['10','12','10','12'])
for j,title in enumerate(['Ring','2-tree']):a.text(.5+2*j,-.23,title,ha='center',color=[C,D][j],transform=a.get_xaxis_transform(),fontweight='bold')
a.set_xlim(-.55,3.55);start(a,'(b)   Gain over reuse');bg(a)
save(f,'F3')
f,ax=plt.subplots(1,2,figsize=(6.92,2.52),gridspec_kw={'wspace':.47})
v=read(9,'performance').query("panel=='primary'").set_index('method')
a=ax[0];b=ax[1]
for k,col,mark,off,lab in [('local',G,'s',(5,2),'Local'),('cal_local',C,'o',(-10,-17),'Gap'),('point_local',P,'^',(6,4),'Point'),('cal_match',D,'D',(-84,4),'Full, calibrated'),('match',N,'v',(-61,-13),'Full, raw')]:
    e=v.loc[k];a.scatter(e.recall,e.prec,s=34,color=col,marker=mark,zorder=3)
    a.annotate(lab,(e.recall,e.prec),off,textcoords='offset points',fontsize=8,color=col)
a.set(xlim=(0,1.08),ylim=(0,1.13),xlabel='Recall',ylabel='Precision');bg(a)
start(a,'(a)   Nominal reference known')
h=read(9,'stress_flips').query("noise=='noisy'").set_index(['method','m'])
for k,col,mark,lab in [('cal_local',C,'o','Local gap'),('point_local',P,'^','Local point'),('cal_match',D,'D','Full gap')]:
    vals=[h.loc[(k,m),'F1'] for m in [256,4096,0]]
    b.plot(range(3),vals,marker=mark,c=col,lw=1.5,ms=4.5,label=lab)
b.set_xticks(range(3),['256','4096','Exact']);b.set(xlabel='Reference shots per candidate',ylabel='Flip F1',ylim=(0,1),xlim=(-.13,2.17))
b.legend(loc='upper left',frameon=False,borderpad=.05,handlelength=1.3,handletextpad=.45);bg(b)
start(b,'(b)   Noise stress test')
save(f,'F4')
f,ax=plt.subplots(1,2,figsize=(6.92,2.43),gridspec_kw={'wspace':.36,'width_ratios':[1.15,1]})
a,b=ax
h=read(9,'budget').query("noise=='noisy' and m==4096").set_index('method')
j=read(9,'cap_mean').set_index('method')
names=['raw_match','cal_match','cal_local','fresh','reuse2','raw_local']
for i,k in enumerate(names):
    a.plot([1000*h.loc[k,'regret'],1000*j.loc[k,'gap']],[i,i],color='#98a8b6',lw=1)
    a.scatter(h.loc[k,'regret']*1000,i,c=C,marker='o',s=24,zorder=3)
    a.scatter(j.loc[k,'gap']*1000,i,edgecolors=D,facecolors='none',lw=1.2,marker='s',s=34,zorder=4)
a.set_yticks(range(6),['Full raw','Full cal.','Local cal.','Grid','Reuse two','Local raw']);a.set_ylim(5.5,-.5);a.set_xlim(0,.8)
a.set_xlabel('Mean loss  (×10⁻³)');start(a,'(a)   Candidate selection')
a.grid(axis='x',lw=.6,c=light)
v=read(9,'budget_graph');u=(v.fresh-v.cal_local)*1000;w=(v.cal_match-v.cal_local)*1000
idx=np.argsort(u)
b.axhline(0,color=N,lw=.75)
b.scatter(range(16),u.iloc[idx],color=C,marker='o',s=18,label='vs grid')
b.scatter(range(16),w.iloc[idx],color=D,marker='^',s=18,label='vs full cal.')
b.set_xlabel('Instance, sorted by grid gain');b.set_ylabel('Local gain  (×10⁻³)')
b.set_xticks([0,4,9,15],[1,5,10,16]);start(b,'(b)   Equal shot counts')
b.set_ylim(min(-.27,w.min()-.08),max(.48,u.max()+.13));b.legend(frameon=False,loc='upper left',borderpad=.1,handletextpad=.3,handlelength=1)
save(f,'F5')
