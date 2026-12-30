"""Step-size sensitivity added after comparing the independent directional jets."""
from analyze import *
def main():
    for t in ['PLAN','analysis','exactM','odeout']:verify(t)
    rows=[]
    for v in graphs_for('M').itertuples():
        s=v.s;z=dict(np.load(D/f'exact_{s}.npz'));q,g=nominal(s)
        d=disp(s,v.n,1,z['mask'])[0]
        lin=q+np.einsum('hkid,id->hk',g,d)
        coarse=(z['plus'][0]+z['minus'][0]-2*z['Q0'])*128
        fine=(z['p2'][0]+z['m2'][0]-2*z['Q0'])*512
        improved=(4*fine-coarse)/3
        a,b=lin+coarse,lin+improved
        rows.append([s,v.n,v.f,np.max(abs(coarse-improved)),np.sum(abs(coarse-improved)>2e-6),
               np.sum(decision(a)!=decision(b)),np.sum(a.argmax(-1)!=b.argmax(-1)),
               np.sum(switch(decision(a))!=switch(decision(b))),np.min(abs(gap(a)))])
    t=pd.DataFrame(rows,columns='s n f max_difference above_allowance sector_changes index_changes switch_changes min_gap'.split())
    print(t.sum().to_dict(),t.max_difference.max());write(t,'precision')
if __name__=='__main__':main()
