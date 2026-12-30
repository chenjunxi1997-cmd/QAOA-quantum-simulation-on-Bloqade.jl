// Diagnostic added after testing. Same finite preparation and prefix.
// Taylor coefficient of the entire tail at zero duration, old S3 convention.
#include "base.cpp"
using std::vector;
using cpx=std::complex<double>;
using T=vector<cpx>;
extern "C" void short_time(int n,double*J,double*W,double* out){
 Spin m(n,J,W);
 int N=m.L;
 const cpx ii(0,-1);
 auto P=[&](T v){for(int i=0;i<N;i++)v[i]*=ii*m.d[i];return v;};
 for(int k=1;k<=8;k++){
    double x=k/4.;
    m.re=m.rr;m.im=m.ii;m.diag(x);m.cheb(.15,7.85);
    V a=m.re,b=m.im;
    for(int clock=0;clock<2;clock++)for(int q=0;q<2;q++){
        m.re=a;m.im=b;m.diag(.25+clock*(2-x));double h=q?-7.85:7.85;
        T w(N);
        for(int i=0;i<N;i++)w[i]=cpx(m.re[i],m.im[i]);
        auto X=[&](const T& v){T y(N);
            for(int bit=1;bit<N;bit*=2)for(int i=0;i<N;i++)y[i]+=v[i^bit];
            for(int i=0;i<N;i++)y[i]*=ii*h;
            return y;};
        auto comm=[&](const T& v){T y=P(X(v)),z=X(P(v));for(int i=0;i<N;i++)y[i]-=z[i];return y;};
        T c=comm(w),pc=P(c),cp=comm(P(w)),xc=X(c),cx=comm(X(w));
        double L=0;
        for(int i=0;i<N;i++){
           cpx lw=(-.002377083333333333)*(pc[i]-cp[i])-.00091875*(xc[i]-cx[i]);
           L+=2*m.c[i]*std::real(std::conj(w[i])*lw);
        }
        *out++=L;
    }
 }
}
