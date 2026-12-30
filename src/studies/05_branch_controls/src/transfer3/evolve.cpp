// Chebyshev propagation for the real diagonal plus site-resolved X field.
// Four columns can share a recurrence in shallow scans. Times are local to
// this segment. Each additional column uses the same input state.
#include <algorithm>
#include <cmath>

template<int P,int Bits> static int propagate(int n,double* __restrict state,
    const double* __restrict diag,const double* __restrict field,
    double R,const double* __restrict times,double* __restrict scratch) {
    const int L=1<<n;
    double *prev=scratch, *cur=scratch+2*L;
    double a[P],coef[P],largest=0;
    for(int q=0;q<P;q++) {
        a[q]=times[q]*R;
        if(!(a[q]>=0 && a[q]<320)) return -1;
        largest=std::max(largest,a[q]);
    }
    std::copy(state,state+2*L,cur);
    std::fill(prev,prev+2*L,0.);
    for(int q=0;q<P;q++){
        double b=::j0(a[q]);
        for(int i=0;i<2*L;i++) state[q*2*L+i]=b*cur[i];
    }
    for(int m=1;m<=600;m++){
        bool tiny=m>largest+6;
        for(int q=0;q<P;q++){
            coef[q]=2*::jn(m,a[q]);
            tiny=tiny && std::abs(coef[q])<1.e-15;
        }
        if(tiny) return m;
        double c=(m==1?1.:2.)/R;
        for(int i=0;i<L;i++) {
            double re=diag[i]*cur[2*i],im=diag[i]*cur[2*i+1];
            if constexpr(Bits!=0) {
                #pragma clang loop unroll(full)
                for(int j=0;j<Bits;j++){
                    int k=2*(i^(1<<j));
                    re+=field[j]*cur[k]; im+=field[j]*cur[k+1];
                }
            } else {
                for(int j=0;j<n;j++){
                    int k=2*(i^(1<<j));
                    re+=field[j]*cur[k]; im+=field[j]*cur[k+1];
                }
            }
            prev[2*i]+=c*im; prev[2*i+1]-=c*re;
            for(int q=0;q<P;q++){
                int k=2*(L*q+i);
                state[k]+=coef[q]*prev[2*i]; state[k+1]+=coef[q]*prev[2*i+1];
            }
        }
        std::swap(prev,cur);
    }
    return -1;
}
extern "C" int gate(int n,int p,double *v,const double *d,const double *x,double R,const double *t,double *buf) {
    if(p==4) return propagate<4,0>(n,v,d,x,R,t,buf);
    if(p!=1) return -1;
    if(n==18) return propagate<1,18>(n,v,d,x,R,t,buf);
    if(n==16) return propagate<1,16>(n,v,d,x,R,t,buf);
    if(n==12) return propagate<1,12>(n,v,d,x,R,t,buf);
    return propagate<1,0>(n,v,d,x,R,t,buf);
}
