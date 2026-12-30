// H = diag + x sum X. As in Phase 1, use Bessel expansion of the
// exponential. No absolute-time comparisons at pulse boundaries.
#include <cmath>
#include <algorithm>
template<int N> static int evolve(double * __restrict v,const double * __restrict d,
                         double x,double bound,double t,double * __restrict buf) {
    constexpr int L=1<<N;
    if(t==0) return 0;
    double a=bound*t;
    if(!(a>0 && a<100)) return -1;
    double *prev=buf,*cur=buf+2*L;
    std::fill(prev,prev+2*L,0.0);
    std::copy(v,v+2*L,cur);
    double b=::j0(a);
    for(int i=0;i<2*L;i++) v[i]*=b;
    for(int m=1;m<=200;m++){
        b=2*::jn(m,a);
        if(m>a+6 && std::abs(b)<1e-15) return m;
        double c=(m==1?1.:2.)/bound;
        for(int i=0;i<L;i++){
            double sr=0.,si=0.;
            #pragma clang loop unroll(full)
            for(int j=0;j<N;j++){
                int k=2*(i^(1<<j));
                sr+=cur[k]; si+=cur[k+1];
            }
            double re=d[i]*cur[2*i]+x*sr, im=d[i]*cur[2*i+1]+x*si;
            prev[2*i]+=c*im; prev[2*i+1]-=c*re;
            v[2*i]+=b*prev[2*i]; v[2*i+1]+=b*prev[2*i+1];
        }
        std::swap(prev,cur);
    }
    return -1;
}
extern "C" int pulse(int n,double *v,const double *d,double x,double R,double t,double *buf) {
    if(n==12) return evolve<12>(v,d,x,R,t,buf);
    if(n==14) return evolve<14>(v,d,x,R,t,buf);
    if(n==16) return evolve<16>(v,d,x,R,t,buf);
    return -1;
}
