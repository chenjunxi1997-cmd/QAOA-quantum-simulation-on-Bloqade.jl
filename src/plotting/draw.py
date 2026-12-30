"""Rebuild all six APS figures from numbers only. Run with Python 3, NumPy and Matplotlib."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import os
root=Path(__file__).resolve().parents[2]
out=Path(os.environ.get('QAOA_PLOT_DIR',root/'build'/'figures'))
out.mkdir(parents=True,exist_ok=True)
data=dict(np.load(root/'data'/'pulse_reuse'/'observations.npz'))
d=data['truth'].reshape(50,8,2,2,2,8)
n=data['n']
def avg(x):return .5*(x[n==10].mean(axis=0)+x[n==12].mean(axis=0))
def bysign(h):return h[...,:4].max(-1)-h[...,4:].max(-1)
def evaluate(y):
    g=bysign(y); A=(g[...,0]-g[...,1])/2;B=g.mean(-1)
    j=y.argmax(-1);I=(j[...,0]<4)!=(j[...,1]<4)
    assert np.array_equal(I,abs(A)>abs(B))
    assert np.array_equal(sum(((j[...,0]<k)!=(j[...,1]<k)).astype(int) for k in range(1,8)),abs(j[...,0]-j[...,1]))
    peak=y.max(-1).mean(-1)
    R=peak-np.take_along_axis(y,j[...,::-1,None],axis=-1)[...,0].mean(-1)
    contrast=y[...,0,:]-y[...,1,:]
    win=np.take_along_axis(contrast,j,axis=-1)
    np.testing.assert_allclose((win[...,0]-win[...,1])/2,R,atol=5e-16,rtol=0)
    rs=I*abs(A)
    assert np.min(R-rs)>-1e-13
    return A,B,I,j,peak,R,rs
A,B,I,j,peak,R,rs=evaluate(d)
hat=evaluate(data['predict'].reshape(d.shape))
X=np.stack((I,j[...,0]!=j[...,1],rs,R-rs,R,peak,hat[5]),axis=-1).mean(axis=1)
stats=avg(X)
np.testing.assert_allclose(stats.reshape(4,7),data['metrics'],atol=1e-13)
assert (X[:,1,1,5]<X[:,0,1,5]).sum()==49
shared=data['shared'].reshape(50,5,8,2,2,2,8)[:,:,:,:,1].mean(-2)
sel=shared.argmax(-1)
means=d[:,:,:,1].mean(-2)
achieved=np.take_along_axis(means[:,None],sel[...,None],axis=-1)[...,0]
cost=avg((peak[:,None,:,:,1]-achieved).mean(2)).T
np.testing.assert_allclose(cost,data['losses'],atol=1e-13)
print('Recomputed weighted metrics and common-index losses',stats[:,1].round(7),cost.round(7))
print('Shape and gap checks passed.')
navy='#153D63'; teal='#007868'; verm='#BE4B0C'; gray='#536472'; grid='#DDE3E6'; purple='#70539B'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.2,'mathtext.fontset':'dejavusans',
'axes.linewidth':.72,'axes.labelsize':9.5,'axes.titlesize':9.3,'axes.titlepad':6,'axes.spines.top':False,
'axes.spines.right':False,'axes.labelpad':3,'xtick.major.size':2.8,'ytick.major.size':2.8,
'xtick.labelsize':8.7,'ytick.labelsize':8.7,'xtick.major.pad':3,'ytick.major.pad':2.5,
'lines.linewidth':1.3,'lines.markersize':4.1,'legend.frameon':False,'legend.fontsize':8.65,
'legend.borderpad':.1,'legend.handlelength':1.45,'legend.handletextpad':.42,'legend.columnspacing':.9,
'pdf.fonttype':42,'ps.fonttype':42,'axes.unicode_minus':True,'figure.dpi':125})
def new(h,cols,widths=None,left=.087,right=.985,bottom=.228,top=.855,gap=.32):
    return plt.subplots(1,cols,figsize=(7.0,h),gridspec_kw={'left':left,'right':right,'bottom':bottom,'top':top,
      'wspace':gap,'width_ratios':widths or [1]*cols})
def title(a,letter,t):
    a.set_title('('+letter+')  '+t,loc='left',fontweight='normal')
    a.grid(axis='y',color=grid,lw=.58);a.set_axisbelow(True)
def save(f,i):
    f.canvas.draw();ren=f.canvas.get_renderer()
    for ax in f.axes:
        p=ax.get_tightbbox(ren)
        assert p.xmin>=-1 and p.ymin>=-1 and p.xmax<=f.bbox.width+1 and p.ymax<=f.bbox.height+1,(i,p)
    f.savefig(out/f'fig{i}.pdf',metadata={'Title':f'Rydberg pulse reuse, Fig. {i}','CreationDate':None,'ModDate':None})
    plt.close(f)
# 1. Widths include 50 ns rising and falling edges. The preparation axis is Y.
f,(a,b,c)=new(2.42,3,[1.34,1,1],.022,.99,.245,.85,.39)
title(a,'a','Pulse sequence');a.grid(False)
for base,(u,alpha) in enumerate([(0,0),(0,1),(1,1)]):
    y=2-base; t=0
    for i,(area,col) in enumerate([(.1,purple),(.5,None),(.15,navy),(.25,None),(1.5*alpha,None),
                        (.105,verm),(u/12,None),(.105,verm),(.25-u/6,None),(.105,verm),(u/12,None),(.105,verm)]):
        if col:
            a.plot([t,t+.05,t+area,t+area+.05],[y,y+.56,y+.56,y],color=col,lw=1.05)
            t+=area+.05
        else:
            a.plot([t,t+area],[y,y],color=teal if i==4 else gray,lw=2.3 if i==4 else .75,solid_capstyle='butt')
            t+=area
    assert abs(t-(1.97 if base==0 else 3.47))<1e-12
    a.text(3.54 if base==0 else 2.45,y+.20,['Early, 0','Transfer, 0','Transfer, 1'][base],ha='right',fontsize=8.65)
a.set(xlim=(-.05,3.55),ylim=(-.14,2.77),yticks=[],xticks=[0,1,2,3],xlabel=r'Time ($\mu$s)');a.spines['left'].set_visible(False)
v=d[np.flatnonzero(data['ids']==241010001)[0],0,:,1]
assert v.min()>.365 and v.max()<.565
assert v.argmax(-1).tolist()==[[0,0],[0,2]]
print('Fig. 1(c) directional losses',v[1].max(-1)-v[1,[0,1],[2,0]])
for u,ax in enumerate((b,c)):
    title(ax,'bc'[u],['Zero outer gaps','Equal gaps'][u])
    ax.axvline(1.125,color=gray,ls=':',lw=.85)
    for k,Y in enumerate(v[u]):
        ax.plot(np.arange(1,9)/4,Y,['o-','s--'][k],ms=3.65,color=[navy,verm][k],label=['+','−'][k])
        ax.scatter((Y.argmax()+1)/4,Y.max(),marker='o',fc='none',ec='black',s=62,lw=.7,zorder=5)
    ax.set(ylim=(.357,.574),xlim=(.13,2.08),yticks=[.4,.45,.5,.55],xticks=[.5,1,1.5,2],xlabel=r'First wait $x$ ($\mu$s)')
    if not u:ax.set_ylabel(r'Cut fraction $Q$')
    else:ax.legend(loc='lower left',ncol=1)
save(f,1)
# 2. Retain all fields, including points lying very close to the diagonal.
f,ax=new(2.16,4,left=.087,right=.989,bottom=.258,top=.84,gap=.144)
for t,a in enumerate(ax):
    u,h=divmod(t,2)
    title(a,'abcd'[t],['Early, 0','Transfer, 0','Early, 1','Transfer, 1'][t]);a.grid(False)
    a.plot([0,.148],[0,.148],color=gray,lw=.75)
    for tag,color,mk in [(False,navy,'o'),(True,verm,'^')]:
        k=I[:,:,u,h]==tag
        a.scatter(abs(B[:,:,u,h])[k],abs(A[:,:,u,h])[k],marker=mk,s=11.2,lw=0,fc=color,alpha=.6)
    a.set(xlim=(-.004,.148),ylim=(-.004,.148),xticks=[0,.06,.12],yticks=[0,.06,.12],xlabel=r'Bias $|B|$')
    a.text(.03,.969,f'{100*stats[u,h,0]:.1f}%',transform=a.transAxes,va='top',color=verm,fontweight='bold')
    if not t:a.set_ylabel(r'Odd response $|A|$')
    else:a.set_yticklabels([])
assert max(abs(A).max(),abs(B).max())<.147
save(f,2)
# 3. Identical total times, with sectors and exact indices evaluated separately.
f,(a,b,c)=new(2.51,3,[1,1,1.16],.074,.985,.235,.85,.47)
title(a,'a','Change of winner');title(b,'b','Loss on reuse');title(c,'c','Best cut fraction')
s=stats[:,1]
for k,(lab,col) in enumerate([('Sector',navy),('Index',verm)]):
    a.bar(np.arange(2)+.18*(2*k-1),100*s[:,k],width=.33,color=col,label=lab)
a.set(ylabel='Frequency (%)',ylim=(0,64),yticks=[0,15,30,45,60])
a.legend(loc='upper left',handlelength=1.)
b.bar([0,1],s[:,2]*1e3,.48,color=navy,label='Sector')
b.bar([0,1],s[:,3]*1e3,.48,color=verm,bottom=s[:,2]*1e3,label='Within')
b.set(ylabel=r'Loss ($10^{-3}$)',ylim=(0,9),yticks=[0,2,4,6,8])
b.legend(loc='upper left',handlelength=1.)
for ax in (a,b):ax.set(xticks=[0,1],xticklabels=['Outer 0','Equal'],xlim=(-.55,1.55),xlabel='Gap pattern')
mx=peak[:,:,:,1].mean(axis=1)
lim=[.495,.644]
print('Fig. 3(c) means outside previous visible range',np.count_nonzero((mx[:,0]<.515)|(mx[:,0]>.60)|(mx[:,1]<.50)|(mx[:,1]>.59)))
assert mx.min()>lim[0] and mx.max()<lim[1]
c.plot(lim,lim,color=gray,lw=.8,ls='--')
for k,(nn,mk) in enumerate([(10,'o'),(12,'^')]):
    c.scatter(*mx[n==nn].T,marker=mk,s=21,fc=[navy,verm][k],ec='white',lw=.27,label=str(nn)+' atoms')
c.set(xlabel='Zero outer gaps',ylabel='Equal gaps',xticks=[.50,.54,.58,.62],yticks=[.5,.54,.58,.62],xlim=lim,ylim=lim)
c.legend(loc='upper left',handlelength=.85)
save(f,3)
# 4. Reoptimize both sectors at every spacing. Report interpolation on its own legend line.
f,(a,b)=new(2.5,2,left=.092,right=.982,gap=.37)
title(a,'a','Gap of one 12-atom array');title(b,'b','Endpoint prediction')
u=np.linspace(0,1,1601)
sc=np.polynomial.polynomial.polyval(u-.5,data['coeff'].T).T
y=bysign(sc)*1e3
assert np.count_nonzero(np.diff(np.signbit(y)))==3
a.axhline(0,color=gray,lw=.8)
a.plot(u,y,c=navy,label='Order 8')
a.scatter(np.arange(9)/8,bysign(data['direct'])*1000,color=verm,zorder=4,marker='o',s=17,label='Direct')
a.set(xlabel='Gap parameter $u$',ylabel=r'$G_+$ ($10^{-3}$)',xticks=[0,.25,.5,.75,1])
a.legend(loc='upper left')
for k,t in enumerate(data['orders']):
    b.semilogy(np.arange(9),t,['o-','s--'][k],color=[navy,verm][k],label=['Midpoint','Left endpoint'][k])
b.axhline(float(data['cheb']),color=teal,lw=1.2,ls=':',label='Seven nodes')
b.set(xticks=[0,2,4,6,8],ylim=(1e-8,.08),xlabel='Expansion order',ylabel='Mean absolute error')
b.legend(loc='lower left',bbox_to_anchor=(0,.062),fontsize=8.55,labelspacing=.27)
save(f,4)
# 5. Geometry and state response, both in score units.
f,(a,b)=new(2.55,2,left=.086,right=.98,gap=.455)
title(a,'a','Second-order terms');title(b,'b','Error at estimated positions')
v=data['curvature']*1e3
assert v.min()>0 and v[:,0].max()<.50 and v[:,1].max()<7
for k,nn in enumerate([10,12]):
    a.scatter(*v[n==nn].T,color=[navy,verm][k],marker=['o','^'][k],s=20,ec='white',lw=.29,label=f'{nn} atoms')
a.plot([0,.51],[0,.51],ls='--',color=gray,lw=.8)
a.set(xlim=(0,.51),ylim=(0,7.15),xlabel=r'Geometric ($10^{-3}$)',ylabel=r'Dynamic ($10^{-3}$)')
a.legend(loc='upper left',handlelength=.85)
b.grid(False);b.grid(axis='x',color=grid,lw=.57)
y=data['mae']*1e3
b.barh(np.arange(6),y,height=.58,color=[navy,navy,navy,teal,teal,teal])
b.set(yticks=np.arange(6),yticklabels=['Linear','Pair law','Quadratic','E','AS3','AE'],xlabel=r'Mean absolute error ($10^{-3}$)',xlim=(0,2.21),xticks=[0,.5,1,1.5,2])
b.invert_yaxis()
for k,z in enumerate(y):b.text(z+.048,k,'%.3f'%z,va='center',fontsize=8.6)
save(f,5)
# 6. The left panel uses the archive's simultaneous bands. The right is recalculated from predictions.
f,(a,b)=new(2.52,2,left=.079,right=.99,gap=.316,widths=[.95,1.06])
title(a,'a','Position readout');title(b,'b','One wait for both signs')
for k,nn in enumerate([10,12]):
    v=data['budgets'];v=v[v[:,0]==nn]
    _,sites,err,lo,hi=v.T
    a.errorbar(100*sites/nn+[-1.2,1.2][k],100*err,yerr=np.array([err-lo,hi-err])*100,fmt=['o-','s--'][k],color=[navy,verm][k],label=str(nn)+' atoms',capsize=2.6,elinewidth=.93,lw=1.1)
    b.bar(np.arange(5)+.185*(2*k-1),cost[k]*1000,width=.345,color=[navy,verm][k],label=['Zero outer gaps','Equal gaps'][k])
a.axhline(5,color=gray,ls=':',lw=.86)
a.set(xticks=[0,25,50,75,100],yticks=[0,3,6,9,12],ylim=(-.45,12.95),xlim=(-6,106),xlabel='Sites measured (%)',ylabel='Sector error (%)')
a.legend(loc='upper right')
b.set(xticks=np.arange(5),xticklabels=['None','AE','Score','Full','Oracle'],xlabel='Selection rule',ylim=(0,3.89),yticks=[0,1,2,3],ylabel=r'Loss ($10^{-3}$)')
b.legend(loc='upper right',handlelength=1.)
save(f,6)
print('All six vector PDF files written.')
# Verify the paired contrasts in the text, keeping all eight fields together.
import csv
family=data['family']
rng=np.random.default_rng(260031)
weights=np.zeros((20000,50))
for nn in [10,12]:
    for fam in range(1,6):
        group=np.flatnonzero((family==fam)&(n==nn))
        choice=rng.choice(group,(20000,len(group)))
        for j0 in group: weights[:,j0]=(choice==j0).mean(1)/10
np.testing.assert_allclose(weights.sum(1),1)
with (root/'results'/'tables'/'reuse_contrast.csv').open() as inp:
    rows={r['metric']:r for r in csv.DictReader(inp) if r['test']=='spacing_fixed'}
dy=X[:,1,1]-X[:,0,1]
low,high=np.quantile(weights@dy,[.025,.975],axis=0)
for k,name in enumerate('switch mismatch sector within pulse peak hat_pulse'.split()):
    obs=[avg(dy[:,k]),low[k],high[k]]
    ref=[float(rows[name][item]) for item in ('delta','low','high')]
    np.testing.assert_allclose(obs,ref,rtol=0,atol=2e-14)
    print(name,np.round(obs,9))
print('All seven paired estimates and 95% intervals verified.')


