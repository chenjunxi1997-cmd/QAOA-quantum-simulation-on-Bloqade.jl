"""Additional derivative-based check of each unresolved component. Descriptive only."""
from predict import *
from pathlib import Path
out=Path('summary')
if __name__=='__main__':
    for t in ['PLAN','input','theory','prediction','refcode','reference']:verify(t)
    pred=read('response').query('center==.5').sort_values(['s','a','q','k'])
    seg=pd.read_csv(out/'segments.csv')
    L=read('edges').groupby('s').J.sum()/3
    rows=[]
    for i,t in seg[seg.label==0].iterrows():
        a,b=t.start,t.end
        left,right=seg.loc[i-1],seg.loc[i+1]
        assert left.s==t.s==right.s and left.a==t.a==right.a and left.label*right.label==-1
        z=pred[(pred.s==t.s)&(pred.a==t.a)]
        cf=z[['c'+str(i) for i in range(9)]].values
        w=(a+b)/2-.5;d=(b-a)/2;r=abs(w)+d
        state=z.p8_state.values*r**9
        H=abs(z[['p8_h'+str(i) for i in range(9,17)]].values)
        rem=state*(1+state/2)+H@(r**np.arange(9,17))
        derstate=z.p8_state.values*r**8*(9+L.loc[t.s]*r)
        derrem=derstate+(L.loc[t.s]+derstate)*state+H@(np.arange(9,17)*r**np.arange(8,16))
        y=cf@(w**np.arange(9))
        d1=cf[:,1:]@(np.arange(1,9)*w**np.arange(8))
        d2=abs(cf[:,2:])@(np.arange(2,9)*np.arange(1,8)*r**np.arange(7))
        eps=rem+abs(d1)*d+.5*d2*d**2+1e-10
        de=derrem+d2*d+1e-10
        lo=(y-eps).reshape(2,8);hi=(y+eps).reshape(2,8)
        dl=(d1-de).reshape(2,8);du=(d1+de).reshape(2,8)
        ambiguous=[]
        for q in (0,1):
            gl=lo[q,:4].max()-hi[q,4:].max()
            gu=hi[q,:4].max()-lo[q,4:].max()
            if gl>0 or gu<0:continue
            si=np.where(hi[q,:4]>=lo[q,:4].max())[0]
            li=np.where(hi[q,4:]>=lo[q,4:].max())[0]+4
            lb=dl[q,si].min()-du[q,li].max()
            ub=du[q,si].max()-dl[q,li].min()
            ambiguous.append((q,lb,ub,','.join(str(h+1) for h in si),','.join(str(h+1) for h in li)))
        assert len(ambiguous)>0
        q,lb,ub,si,li=ambiguous[0]
        unique=len(ambiguous)==1 and (lb>0 or ub<0)
        rows.append([t.panel,t.s,t.a,a,b,int(left.label),int(right.label),len(ambiguous),q,si,li,lb,ub,unique])
    y=pd.DataFrame(rows,columns='panel s a start end left right ambiguous_signs q short_indices long_indices lower_slope upper_slope unique'.split())
    y.to_csv(out/'roots.csv',index=False)
    print(y.groupby('panel').unique.agg(['sum','size']))
    print(y.loc[~y.unique].to_string(index=False))
    print(y.loc[y.s.isin([131250008,131250014])].to_string(index=False))

