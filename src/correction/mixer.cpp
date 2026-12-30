// Fixed 12-site audit only. Apply exp(-itH) without ever constructing a
// waveform. H is real diagonal plus transverse X terms. Complex data are
// interleaved as in Julia. R bounds the spectrum by the triangle inequality.
#include <cmath>
#include <algorithm>
constexpr int n = 4096;
static int propagate(double *out, const double *decay, const double *diag, const double *x,
                     double R, double t, double *work) {
    if (t == 0) return 0;
    const double a = t*R;
    if (!(a>0 && a<100)) return -1;
    double *prev=work, *cur=work+2*n;
    std::fill(prev,prev+2*n,0.);
    std::copy(out,out+2*n,cur);
    const double j0=::j0(a);
    for(int k=0;k<2*n;++k) out[k]*=j0;
    // w_m = (-i)^m T_m(H/R) psi. w_{m+1}=w_{m-1}-2i(H/R)w_m.
    // Once m > a, the Bessel envelope decreases; keep extra guard terms.
    for(int m=1;m<=200;++m) {
        const double b=2*::jn(m,a);
        if(m>a+6 && std::abs(b)<1e-15) return m;
        const double c=(m==1?1.:2.)/R;
        for(int k=0;k<2*n;k+=2) {
            double re=diag[k/2]*cur[k], im=diag[k/2]*cur[k+1];
            #pragma clang loop unroll(full)
            for(int j=0;j<12;++j) {
                int q=k^(2<<j);
                re+=x[j]*cur[q]; im+=x[j]*cur[q+1];
            }
            if(decay) {
                re-=decay[k/2]*cur[k+1];
                im+=decay[k/2]*cur[k];
            }
            prev[k]+=c*im; prev[k+1]-=c*re;
            out[k]+=b*prev[k]; out[k+1]+=b*prev[k+1];
        }
        std::swap(prev,cur);
    }
    return -1;
}

extern "C" int mix12(double *out, const double *diag, const double *x,
                     double R, double t, double *work) {
    return propagate(out,nullptr,diag,x,R,t,work);
}
// For trajectory simulation only. The imaginary part of the diagonal
// describes no-jump evolution. Check against the original Arnoldi backend.
extern "C" int nojump12(double *out, const double *diag, const double *decay,
                         const double *x, double R, double t, double *work) {
    return propagate(out,decay,diag,x,R,t,work);
}
