// Independent unitary product solver. The diagonal is formed in occupations.
#include <vector>
#include <cmath>
#include <algorithm>
#include <cassert>
#include <map>
#include <array>
using V=std::vector<double>;
struct K { V x,y; explicit K(int N):x(N),y(N){} };
struct Split {
 int n,L,l; V d,w;
 std::map<double,K> ph;
 K psi;
 double drift=0;
 Split(int n,int l,double*J,double*W,double*offset):n(n),L(1<<n),l(l),d(L),w(L),psi(L) {
   for(int i=0;i<n;++i){
      double q=offset[i];
      for(int j=0;j<n;++j)q+=2*J[i*n+j];
      for(int b=0;b<L;++b)if(b&(1<<i))d[b]-=q;
      for(int j=0;j<i;++j){
          double z=4*J[i*n+j],c=W[i*n+j];
          for(int b=0;b<L;++b){
              int v=(b>>i)&1,u=(b>>j)&1;
              d[b]+=z*(u&v);w[b]+=c*(u^v);
          }
      }
   }
   psi.x[0]=1;
 }
 void phase(double t) {
    if(t==0)return;
    auto [it,inserted]=ph.try_emplace(t,L);auto&v=it->second;
    if(inserted)for(int b=0;b<L;b++){v.x[b]=cos(t*d[b]);v.y[b]=sin(t*d[b]);}
    double* __restrict__ x=psi.x.data();double* __restrict__ y=psi.y.data();
    const double* __restrict__ a=v.x.data();const double* __restrict__ c=v.y.data();
    for(int b=0;b<L;++b){double r=a[b]*x[b]+c[b]*y[b];y[b]=a[b]*y[b]-c[b]*x[b];x[b]=r;}
 }
 void drive(double area,bool yaxis) {
    double a=cos(area),c=sin(area);
    double* __restrict__ x=psi.x.data(); double* __restrict__ y=psi.y.data();
    for(int h=1;h<L;h*=2)for(int j=0;j<L;j+=2*h){
      if(yaxis)for(int b=j;b<j+h;++b){
       double r=x[b],v=y[b],s=x[b+h],z=y[b+h];
       x[b]=a*r-c*s;y[b]=a*v-c*z;x[b+h]=a*s+c*r;y[b+h]=a*z+c*v;
      }
      else for(int b=j;b<j+h;++b){
       double r=x[b],v=y[b],s=x[b+h],z=y[b+h];
       x[b]=a*r+c*z;y[b]=a*v-c*s;x[b+h]=a*s+c*v;y[b+h]=a*z-c*r;
      }
    }
 }
 void pulse(double dur,double h,bool y=false){
    for(int r=0;r<3;r++){
       double dt=(r==1?dur-.05:.05)/l;
       phase(.5*dt);
       for(int a=0;a<l;a++){
          double f=(a+.5)/l;
          drive(h*dt*(r==1?1.:(r==0?f:1.-f)),y);
          phase(a+1==l?.5*dt:dt);
       }
    }
 }
 double val(){
    double norm=0.,v=0.;
    for(int i=0;i<L;++i){double r=psi.x[i]*psi.x[i]+psi.y[i]*psi.y[i];norm+=r;v+=w[i]*r;}
    drift=std::max(drift,std::abs(norm-1));return v;
 }
 void go(double*out){
    pulse(.10,2.5*acos(-1.),true);K ini=psi;
    for(int k=1;k<=8;k++){
       psi=ini;phase(.25*k);pulse(.15,7.85);phase(.25);K v=psi;
       for(int a=0;a<2;a++)for(int q=0;q<2;q++){
          psi=v;if(a)phase(2-.25*k);
          double h=q?-7.85:7.85;
          pulse(.105,h);K start=psi;
          for(int u=0;u<2;u++){
             psi=start;
             for(int j=0;j<3;j++){phase(j==1?.25-u/6.:u/12.);pulse(.105,h);}
             out[8*(4*u+2*a+q)+k-1]=val();
          }
       }
    }
 }
};
extern "C" double go(int n,double*j,double*w,double*offset,double*out,int l){
    Split z(n,l,j,w,offset);z.go(out);return z.drift;
}
