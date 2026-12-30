from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':'#19344e','axes.edgecolor':'#718596','axes.labelcolor':'#19344e','axes.titlesize':10,'axes.titleweight':'bold','axes.spines.right':False,'axes.spines.top':False,'xtick.color':'#455e6d','ytick.color':'#455e6d','legend.fontsize':8.2,'axes.titlepad':9,'pdf.fonttype':42})
def read(k,b=False):return pd.read_csv(('secondary/' if b else '')+'data/'+k+'.csv')
N='#162f50';C='#00746B';O='#be4c23';G='#90adbb';L='#dfe6e9'
def canvas(w=.35):
    f,ax=plt.subplots(1,2,figsize=(7.1,2.52),gridspec_kw={'wspace':w})
    for a in ax:a.grid(axis='y',color=L,lw=.6);a.set_axisbelow(True);a.tick_params(length=3,pad=3)
    return f,ax[0],ax[1]
def save(f,name):
    f.savefig('fig/'+name+'.pdf',bbox_inches='tight',pad_inches=.05,metadata={'CreationDate':None})
    plt.close(f)
Path('fig').mkdir(exist_ok=True)
t=read('timing');c=read('intervals').set_index('name')
f,a,b=canvas(.34)
a.set_title('(a)  Move the diagonal intervals',loc='left')
z=t.pivot(index='s',columns='tail',values='B')
vals=z[['0','0.25','0.5','0.75','1']].values
x=np.arange(5)/4
for v in vals:a.plot(x,v,lw=.55,color=G,alpha=.38)
a.axhline(0,color=N,lw=.75);a.plot(x,vals.mean(0),'-o',color=C,lw=2,ms=5)
a.set(xticks=x,xticklabels=['0','.25','.50','.75','1'],xlabel='Redistribution fraction  u',ylabel='Signed contrast  B',ylim=(-.083,.18))
b.set_title('(b)  Uniform partitions',loc='left');b.axhline(0,color=N,lw=.75)
for j,(key,label) in enumerate(zip(['p3','p4','1'],['p3_B','p4_B','1_B'])):
    v=z[key].values; iv=c.loc[label]
    b.scatter(j+np.random.default_rng(j).uniform(-.165,.165,len(v)),v,s=8,alpha=.57,c=G,lw=0)
    b.errorbar(j,iv['mean'],yerr=[[iv['mean']-iv.lo],[iv.hi-iv['mean']]],fmt='D',ms=4,capsize=4,lw=1.6,color=N)
b.set(xticks=[0,1,2],xticklabels=['3','4','5'],xlabel='Number of layers  p',ylabel='Signed contrast  B',ylim=(-.083,.18),xlim=(-.48,2.48))
save(f,'F1')
f,a,b=canvas(.38)
df=read('factorial').query("tail=='p3'").groupby(['s','model'])[['peak','loss']].mean().reset_index()
for ax,key,title,lab in [(a,'peak','(a)  Best score on the grid','Mean peak score'),(b,'loss','(b)  Reuse of the nominal winner','Mean selection loss')]:
    v=df.pivot(index='s',columns='model',values=key);ax.set_title(title,loc='left')
    for pair,name,col,off in [(['prep','area'],'Restored preparation',C,.014),(['low','mix'],'Reduced preparation',O,-.014)]:
        m=v[pair].mean().values;err=1.96*v[pair].sem().values
        ax.plot(np.arange(2)+off,m,marker='o' if col==C else 's',label=name,c=col,lw=1.8,ms=5)
        for j,q in enumerate(m):
            if key=='loss':
                ax.text(j+off+(.055 if j else -.055),q+(.003 if j==0 else -.002),f'{q:.3f}',c=col,ha='left' if j else 'right',va='center',fontsize=8)
                continue
            ax.text(j+off,q+(.005 if col==C else -.0055),f'{q:.3f}',c=col,ha='center',va='bottom' if col==C else 'top',fontsize=8)
    ax.set_xticks([0,1],['Reduced','Restored']);ax.set_xlabel('Mixer area');ax.set_ylabel(lab);ax.set_xlim(-.23,1.23)
a.set_ylim(.441,.591);b.set_ylim(-.024,.151);b.set_xlim(-.35,1.35)
a.legend(loc='lower left',frameon=False,borderpad=0,handlelength=1.3,fontsize=7.6)
save(f,'F2')
f,a,b=canvas(.36)
for ax,more,title in [(a,False,'(a)  Main panel  ·  60 graphs'),(b,True,'(b)  Cubic panel  ·  32 graphs')]:
    v=read('optimization',more);ax.set_title(title,loc='left')
    for j,key in enumerate(['ideal3','device3','ideal5']):
        t=v[v.regime==key].loss_screen.to_numpy()*100;h=t[t>1.e-9]
        ax.scatter(j+np.linspace(-.11,.11,len(h)) if len(h)>1 else np.full(len(h),j),h,s=24,color=O,marker='o',lw=0)
        ax.text(j,-.41,str(len(t)-len(h))+' ties',fontsize=7.8,ha='center',color=C)
    ax.axhline(.5,ls='--',color=N,lw=1)
    ax.axhline(0,color=G,lw=.8)
    ax.set_ylim(-.6,4.35);ax.set_xlim(-.5,2.5)
    ax.set_xticks([0,1,2],['Ideal 3','Ramps 3','Ideal 5']);ax.set_ylabel('Loss in r  (percentage points)')
save(f,'F3')
