from engine import *
from scipy.sparse import diags,csr_matrix
from scipy.sparse.linalg import expm_multiply
from scipy.integrate import solve_ivp
from multiprocessing import Pool
# Independent n_i basis including the usually dropped scalar. Uses raw coordinates and target weights.
class Lab:
    def __init__(self,s,d,model):
        x,e=tables();x=x[x.s==s];e=e[e.s==s];n=len(x[x.d==0]);self.n=n
        b=np.arange(1<<n);m=(b[:,None]>>np.arange(n))&1
        i=e.i.values;j=e.j.values;W=e.w.values
        def data(f,cols):
            a=x[x.d==f].sort_values('i')[cols].to_numpy()
            r=a[i]-a[j];return 2*np.pi*862690/(np.sum(r*r,axis=1)**3)
        v=data(d,['x','y','z'])
        v0=data(0 if model in ['slots','area','frozen'] else d,['mx','my','mz'] if model in ['measured','mq'] else ['x','y','z'])
        delta=(np.bincount(i,v0,minlength=n)+np.bincount(j,v0,minlength=n))/2
        if model not in ['exact','measured']:delta=np.round(delta/.05)*.05
        self.D=(m[:,i]*m[:,j])@v-m@delta
        self.L= -m@(delta-delta.max())
        self.C=(m[:,i]^m[:,j])@W/W.sum()
        R=csr_matrix((len(b),len(b)),dtype=float)
        for t in range(n):
            a=b[m[:,t]==0];R+=csr_matrix((np.ones(len(a)),(a+(1<<t),a)),shape=R.shape)
        self.X=R+R.T;self.Y=1j*(R-R.T)
        self.model=model
    def begin(self):
        u=np.zeros(len(self.C),complex);u[0]=1;return u
    def energy(self,w):return (abs(w)**2)@self.C
    def coast(self,w,t):return np.exp(-1j*t*self.D)*w
    def flat(self,w,t,z):return expm_multiply(-1j*t*(diags(self.D)+z),w)
    def pulse(self,w,t,z,first=False,last=False):
        if self.model not in ('area','slots'):return self.flat(w,t,z)
        T=round(t*1000)+(50 if self.model=='area' else 0)
        left=50 if T>=150 else T//2;right=50 if T>=150 else T-left
        pts=sorted({0,T,left,T-right,50 if first else 0,T-50 if last else T})
        def fun(v,w):
            k=v*1000
            rel=min(1.,k/50 if first else 1.,(T-k)/50 if last else 1.)
            return -1j*((self.D+(rel-1)*self.L)*w+min(1.,k/left,(T-k)/right)*(z@w))
        for a,b in zip(pts,pts[1:]):
            sol=solve_ivp(fun,(a/1000,b/1000),w,rtol=3e-12,atol=2e-14,method='DOP853')
            assert sol.success
            w=sol.y[:,-1]
        return w
    def score(self,h):
        w=self.pulse(self.begin(),.1,(2.5*np.pi)*self.Y,first=True)
        for j in range(int(h[0])):
            w=self.coast(w,h[2+j])
            w=self.pulse(w,h[7+j],7.85*(h[1] if j else 1)*self.X,last=j==int(h[0])-1)
        return self.energy(w)
def moments(p):
    t=f=a=b=0.
    for j in range(p-1):
        m=.42/(p-1);d=.25/(p-2) if j<p-2 else 0.
        a+=((t+m)**3-t**3)/3
        b+=((f+m)**3-f**3)/3+(f+m)**2*d
        t+=m+d;f+=m
    return np.array([a,b])
def theory(s):
    l=Lab(s,0,'exact')
    da,db=(moments(5)-moments(3))/2
    w=l.pulse(l.begin(),.1,2.5*np.pi*l.Y)
    w=l.pulse(l.coast(w,.75),.15,7.85*l.X)
    w=l.coast(w,1.5)
    out=[];tang=[]
    for q in (0,1):
        z=7.85*(1-2*q)*l.X
        def A(x):return -1j*l.D*x
        def B(x):return -1j*(z@x)
        def C(x):return A(B(x))-B(A(x))
        cubic=da*(A(C(w))-C(A(w)))-db*(B(C(w))-C(B(w)))
        def tail(u,v=1.):
            a=w.copy()
            for j in [u/12,.25-u/6,u/12,0.]:
                a=l.coast(l.flat(a,.105*v,z),j*v)
            return a
        # exact tangent of the five-slot product in the laboratory basis
        a=w.copy();g=np.zeros_like(w)
        for t,dt in zip([0.,.25,0.,0.],[1/12,-1/6,1/12,0.]):
            a=l.coast(l.flat(a,.105,z),t)
            g=l.coast(l.flat(g,.105,z),t)+dt*A(a)
        der=2*np.real(np.vdot(a,l.C*g))
        for du in [1.e-3,1.e-4,1.e-5]:
            fd=(-3*l.energy(a)+4*l.energy(tail(du))-l.energy(tail(2*du)))/(2*du)
            tang.append(dict(s=s,q=q,step=du,der=der,fd=fd,error=abs(der-fd)))
        for v in [1.,.5,.25,.125,.0625,.03125,.015625,1/128,1/256]:
            a=tail(0,v);b=tail(1,v);u=b-a
            out.append(dict(s=s,q=q,v=v,da=da,db=db,norm=np.linalg.norm(u),
              relative=np.linalg.norm(u-v**3*cubic)/np.linalg.norm(u),score=l.energy(b)-l.energy(a),
              leading=v**3*2*np.real(np.vdot(w,l.C*cubic))))
    return out,tang
def compare(s):
    rows=[]
    for m in ['slots','area','exact','mq','quant','frozen','measured']:
        l=Lab(s,1,m)
        for t,q in product(['p3','1'],[0,1]):
            h=point(s,t,1,q,3,m in ['slots','area'])
            rows.append(dict(s=s,d=1,tail=t,q=q,model=m,Qlab=l.score(h)))
    z=read('search')
    for reg,d,m in [('ideal3',0,'exact'),('ideal5',0,'exact'),('device3',1,'area')]:
        u=z[(z.s==s)&(z.regime==reg)&(z.arm.isin(['S','L']))]
        r=u.loc[u.Q.idxmax()];p=int(reg[-1])
        a=np.array([r['g'+str(i+1)] for i in range(p)])/1000
        b=np.array([r['b'+str(i+1)] for i in range(p)])/1000
        rows.append(dict(s=s,d=d,tail=reg,q=r.q,model=m,Qlab=Lab(s,d,m).score(pack(a,b,r.q)),Q=r.Q))
    return rows
if __name__=='__main__':
    for name in ['PLAN','engine','input','nominal','device','trace','theory']:verify(name)
    ids=read('graphs').query('n==10').groupby('f').s.first().tolist()
    tables()
    with Pool(5) as pool:
        v=pool.map(theory,ids)
        h=pd.DataFrame(sum([x[0] for x in v],[]));t=pd.DataFrame(sum([x[1] for x in v],[]))
        print('moments:',moments(3),moments(5),(moments(5)-moments(3))/2)
        print(h.groupby('v').agg(norm=('norm','median'),relative=('relative','median')).to_string())
        print(t.groupby('step').error.max(),flush=True)
        h.to_csv(D/'cubic.csv',index=False);t.to_csv(D/'tangents.csv',index=False)
        z=pd.DataFrame(sum(pool.map(compare,ids),[]))
    y=read('device').query('a==1 and k==3')
    z=z.merge(y[['s','d','tail','q','model','Q']].rename(columns={'Q':'Q2'}),on=['s','d','tail','q','model'],how='left',validate='one_to_one')
    z.Q=z.Q.fillna(z.Q2);z['err']=abs(z.Q-z.Qlab)
    print(z.groupby('model').err.agg(['size','max']))
    assert z.err.notna().all() and len(z)==155 and z.err.max()<5e-10
    assert t[t.step==1e-5].error.max()<2e-8
    z.to_csv(D/'lab.csv',index=False)

