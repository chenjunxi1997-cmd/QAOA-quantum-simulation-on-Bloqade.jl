from analyze import *
for name in ['PLAN','engine','input','Mcoef','Mref','calibration','calout']:verify(name)
m=read('Mref').query("case=='L' and n==10")
c=read('calibration')
rows=[]
for (s,rep),h in c.groupby(['s','rep']):
    z=m[m.s==s].sort_values(['a','q','k'])[['Z','F']].values.T.reshape(2,2,2,8)
    d={t:j.sort_values(['a','q','k'])[['Z','F']].values.T.reshape(2,2,2,8) for t,j in h.groupby('kind')}
    delta=np.abs(d['frozen']-d['field']-d['retuned']+z).mean()
    for tag,v in d.items():
        a=v.max(3)-np.take_along_axis(v,z.argmax(3)[...,None],3)[...,0]
        rows.append(dict(s=s,rep=rep,kind=tag,mae=abs(v-z).mean(),maxerr=abs(v-z).max(),sector=np.sum((gaps(v)>=0)!=(gaps(z)>=0)),switch=np.sum(sw(gaps(v))!=sw(gaps(z))),peak=np.sum(v.argmax(3)!=z.argmax(3)),regret=a.mean(),worst=a.max(),nonadd=delta))
w=pd.DataFrame(rows);write(w,'fresh')
ys=w.groupby('kind').agg(mae=('mae','mean'),sector=('sector','sum'),switch=('switch','sum'),peak=('peak','sum'),loss=('regret','mean'),worst=('worst','max'),nonadd=('nonadd','mean')).reset_index()
print(ys.to_string(index=False));write(ys,'calibration')
a=w.groupby(['s','kind']).mean(numeric_only=True).reset_index().pivot(index='s',columns='kind',values='mae')
print('mean drift decreases on',(a.frozen>a.retuned).sum(),'graphs of',len(a))
print('decrease',1-a.retuned.mean()/a.frozen.mean())
for item in ['regret','sector','switch']:
    dup=w.groupby(['s','kind'])[item].mean().reset_index().pivot(index='s',columns='kind',values=item)
    print(item,'better',(dup.retuned<dup.frozen).sum(),'worse',(dup.retuned>dup.frozen).sum())
u=pd.read_csv(out/'contrasts.csv')
s=u.query("case in ['LJ','SJ']").groupby('s').mean(numeric_only=True)
print('mean shares TP PZ ZF',(s[['TP','PZ','ZF']].mean()/s.TF.mean()).to_numpy())
print('P>Z sign count',sum(s.PZ>0))
print(s[['T','P','Z','F','TP','PZ','ZF','TF','deltaTZ','deltaPZ','deltaZF']].mean().to_string())
print('individual switch count changes between P and Z',sum((s.P0!=s.Z0)|(s.P1!=s.Z1)))
z=pd.read_csv(out/'transfer.csv').query("case in ['LJ','SJ']")
print('naive joint drift',len(z),z.mae.mean(),z.bad_switch.sum(),z.bad_sector.sum(),z.bad_peak.sum(),z.regret.mean(),z.max_loss.max())
print('switch always same baseline incorrect',pd.read_csv(out/'sectors.csv').query("case in ['LJ','SJ']").actual_switch.sum())
