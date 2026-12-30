"""Descriptive analysis after inspection of the four primary tests.
Whole-interval decision enclosures using the midpoint 8th degree series."""
from predict import *
from math import factorial
from pathlib import Path
out=Path('summary')
N=4096
h=.5/N
mid=(np.arange(N)+.5)/N-.5
r=abs(mid)+h
power=np.vstack([mid**i for i in range(9)])
# Safe local variation via |p'(z)|h plus all terms from second order up.
dp=np.vstack([np.zeros_like(mid)]+[i*mid**(i-1) for i in range(1,9)])
from math import comb
vr=np.vstack([sum([comb(i,j)*abs(mid)**(i-j)*h**j for j in range(2,i+1)],np.zeros(N)) for i in range(9)])
rhi=np.vstack([r**i for i in range(9,17)])
def gap(y):return y[:,:4].max(1)-y[:,4:].max(1)
def enc(z):
    cf=z[['c'+str(i) for i in range(9)]].values
    unif=z.p8_state.values[:,None]*r**9
    ub=unif*(1+unif/2)+abs(z[['p8_h'+str(i) for i in range(9,17)]].values)@rhi
    spe=.5*(z.width.values[:,None]*r/3)**9/factorial(9)
    v=cf@power
    eps=h*abs(cf@dp)+abs(cf)@vr+np.minimum(ub,spe)+1e-10
    lo=(v-eps).reshape(2,8,N)
    hi=(v+eps).reshape(2,8,N)
    gl=lo[:,:4].max(1)-hi[:,4:].max(1);gu=hi[:,:4].max(1)-lo[:,4:].max(1)
    sector=np.where(gl>=0,1,np.where(gu<0,-1,0))
    return sector[0]*sector[1],gl,gu
def series(a):
    keep=a[a!=0]
    return np.count_nonzero(keep[1:]!=keep[:-1])
if __name__=='__main__':
    for t in ['PLAN','input','theory','prediction','refcode','reference']:verify(t)
    pred=read('response').query('center==.5').sort_values(['s','a','q','k'])
    y=read('ref').sort_values(['s','a','q','k','u']).truth.values.reshape(-1,2,8,9)
    by=[];parts=[]
    for i,((tag,s,a),z) in enumerate(pred.groupby(['panel','s','a'],sort=False)):
        lab,gl,gu=enc(z)
        gt=gap(y[i]);sw0=np.where(gt>=0,1,-1).prod(0)
        for jj in (np.maximum(np.arange(9)*N//8-1,0),np.minimum(np.arange(9)*N//8,N-1)):
            assert (gt>=gl[:,jj]).all() and (gt<=gu[:,jj]).all()
            assert np.all((lab[jj]==0)|(lab[jj]==sw0))
        changes=series(lab);coarse=series(sw0)
        by.append([tag,s,a,np.mean(lab!=0),np.mean(lab==-1),np.mean(lab!=1),changes,coarse,changes>coarse])
        b=np.r_[0,np.flatnonzero(np.diff(lab)!=0)+1,N]
        for j,k in zip(b[:-1],b[1:]):parts.append([tag,s,a,j/N,k/N,lab[j]])
    B=pd.DataFrame(by,columns='panel s a certified switch_length_lo switch_length_hi changes_lower grid_changes more'.split())
    A=pd.DataFrame(parts,columns='panel s a start end label'.split())
    A.to_csv(out/'segments.csv',index=False);B.to_csv(out/'continuous.csv',index=False)
    print(B.groupby('panel').agg(coverage=('certified','mean'),minimum=('certified','min'),whole=('certified',lambda x:(x==1).sum()),switch_length_lo=('switch_length_lo','mean'),switch_length_hi=('switch_length_hi','mean'),changes=('changes_lower','sum'),grid=('grid_changes','sum'),more=('more','sum')).to_string())
    print(B[B.more].head(12).to_string(index=False))
    print(B.groupby(['panel','changes_lower']).size())
    print('OK')

