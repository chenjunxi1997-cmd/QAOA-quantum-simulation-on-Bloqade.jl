from evaluate import *
verify('nonlinear')
r=read('nonlinear').fillna({'method':'None'})
p=r.groupby(['estimator','method'])[['error','sw_err','peak_err','loss','mae']].mean().reset_index()
print(p.to_string(index=False))
write(p,'secondary')
labels,ix=drawset(read('graphs').query("n==10"))
z=r.groupby(['s','method','estimator']).error.mean().unstack([2,1]).loc[labels]
rows=[]
for mode in ['plug','linear','translated','corrected']:
    for name in ['Strength','Random','Gap','Score','Force','All','None']:
        v=(z[mode,name]-z[mode,'Risk']).values
        lo,hi=np.quantile(v[ix].mean(1),[.025,.975])
        rows.append([mode,name,v.mean(),lo,hi])
w=pd.DataFrame(rows,columns=['estimator','base','difference','lo','hi'])
print(w[w.estimator=='plug'].to_string(index=False));write(w,'secondary_ci')
