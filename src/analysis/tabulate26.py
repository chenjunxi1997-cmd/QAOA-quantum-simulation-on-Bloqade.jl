from reuse import *
def write(name,rows):
    Path('tables/'+name+'.tex').write_text('\n'.join(' & '.join(str(x) for x in row)+r'\\' for row in rows)+'\n',newline='\n')
g=pd.read_csv('tables/reuse.csv')
rows=[]
for k,r in g.groupby('k'):
    r=r.sort_values(['u','clock'])
    rows.append([k]+[f'{x*100:.2f}' for x in r.switch]+[f'{x*1000:.3f}' for x in r[r.clock==1].sector])
write('sweep',rows)
v=pd.read_csv('tables/panels.csv').set_index('sample')
t=pd.read_csv('tables/reuse_size.csv').query("k==4 and clock==1")
rows=[]
for lab in ['R','DM','DL','DX','WR','WL','WS','WLP','WLA','WLD','WLJ','WSJ','CM','CX','CH','M','L14','L16','S']:
    if lab in v.index:
        a=v.loc[lab]
        row=[a.sw0,a.sw1,a.r0,a.r1,a.d0,a.d1,a.peakchange]
    else:
        if lab=='M':a=g.query("clock==1 and k==4")
        else:
            a=t[t.panel==lab[0]]
            if lab.startswith('L'):a=a[a.n==int(lab[1:])]
        a=a.sort_values('u')
        row=[*a.switch,*a.sector,*a.pulse,a.peak.iloc[1]-a.peak.iloc[0]]
    rows.append([lab]+[f'{y*100:.2f}' if j<2 else f'{y*1000:.3f}' for j,y in enumerate(row)])
write('panels',rows)
q=pd.read_csv('tables/choice.csv')
rows=[]
for key,lab in [('known','Known positions'),('nominal','No readings'),('AE','AE, affine risk'),('plug','Full plug-in, affine risk'),('Score','AE, score gradients'),('Strength','AE, strength'),('Random','AE, random sites')]:
    a=q[q.method==key].sort_values('u')
    rows.append([lab]+[f'{x*1000:.3f}' for x in [*a.regret,*a.excess,*a.random]])
write('share',rows)
g=read('summary/primary.csv')
write('primary',[[[r'Linear minus AE error',r'AE minus linear cut',r'AE minus plug-in error',r'AE sector error'][i]]+[f'{100*x:.5f}' for x in [row.estimate,row.lo,row.hi]]+[[r'$l>0$',r'$l>0$',r'$h<0.5$',r'$h<5$'][i],'Yes' if row.passed else 'No'] for i,row in g.iterrows()])
