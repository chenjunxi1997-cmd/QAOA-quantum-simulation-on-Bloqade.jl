#include <cmath>
#include <vector>
#include <complex>
#include <algorithm>
#include <cassert>
using V=std::vector<double>;
constexpr double pi=3.14159265358979323846;
struct Spin {
    int n,L;
    V d,c,occ,re,im,pr,pii,ar,ai,rr,ii;
    double R;
    Spin(int n,const double*J,const double*W):n(n),L(1<<n),d(L),c(L),occ(L),re(L),im(L),pr(L),pii(L),ar(L),ai(L),rr(L),ii(L){
        R=0;
        for(int i=0;i<n;++i)for(int j=0;j<i;++j){
            R+=fabs(J[i*n+j]);
            for(int k=0;k<L;++k){
                int f=((k>>i)^(k>>j))&1;
                d[k]+=J[i*n+j]*(1-2*f);c[k]+=W[i*n+j]*f;
            }
        }
        for(int k=0;k<L;++k)occ[k]=__builtin_popcount(k);
        re[0]=1;cheb(.1,2.5*pi);
        for(int k=0;k<L;++k){
            int j=int(occ[k])%4;
            if(j&1){std::swap(re[k],im[k]);re[k]*=-1;}
            if(j>=2){re[k]*=-1;im[k]*=-1;}
        }
        rr=re;ii=im;
    }
    void cheb(double t,double field){
        double rad=R+n*fabs(field);
        std::fill(pr.begin(),pr.end(),0.);std::fill(pii.begin(),pii.end(),0.);
        ar=re;ai=im;
        double b=::j0(rad*t);
        for(int k=0;k<L;++k){re[k]*=b;im[k]*=b;}
        // u_m=(-i)^m T_m(H/rad)u_0
        for(int m=1;m<=256;++m){
            b=2*::jn(m,t*rad);
            if(m>t*rad+6 && fabs(b)<2.e-16)return;
            double f=(m==1?1.:2.)/rad;
            for(int k=0;k<L;++k){
                double a=d[k]*ar[k],z=d[k]*ai[k];
                for(int j=0;j<n;++j){
                    int v=k^(1<<j);
                    a+=field*ar[v];z+=field*ai[v];
                }
                pr[k]+=f*z;pii[k]-=f*a;
                re[k]+=b*pr[k];im[k]+=b*pii[k];
            }
            ar.swap(pr);ai.swap(pii);
        }
        assert(false);
    }
    void diag(double t,double angle=0.){
        for(int k=0;k<L;++k){
            double x=t*d[k]+angle*occ[k],a=cos(x),b=sin(x);
            double z=a*re[k]+b*im[k]; im[k]=a*im[k]-b*re[k];re[k]=z;
        }
    }
    void rx(double t){
        double a=cos(7.85*t),b=sin(7.85*t);
        for(int h=1;h<L;h*=2)for(int s=0;s<L;s+=2*h)for(int j=s;j<s+h;++j){
            double r=re[j],z=im[j],v=re[j+h],w=im[j+h];
            re[j]=a*r+b*w;im[j]=a*z-b*v;
            re[j+h]=a*v+b*z;im[j+h]=a*w-b*r;
        }
    }
    void mix(double t,int method){
        if(!method){cheb(t,7.85);return;}
        double u=15.7*t,delta=method==1?t/4:acos(sin(u)/u)/31.4;
        rx(t/2-delta);diag(t/2);rx(2*delta);diag(t/2);rx(t/2-delta);
    }
    void value(int p,const double* a,const double*b,double phi,int method,double*out){
        re=rr;im=ii;
        for(int j=0;j<p;++j){
            diag(a[j],j==1?phi:0.);mix(b[j],method);
            if(!j && !method){
                double x=0,y=0,z=0,w=0;
                for(int k=0;k<L;++k){
                    double prb=re[k]*re[k]+im[k]*im[k];
                    x+=d[k]*prb;y+=d[k]*d[k]*prb;z+=occ[k]*prb;w+=occ[k]*occ[k]*prb;
                }
                out[1]=sqrt(std::max(0.,y-x*x));out[2]=sqrt(std::max(0.,w-z*z));
            }
        }
        double norm=0.,v=0.;
        for(int k=0;k<L;++k){
            double q=re[k]*re[k]+im[k]*im[k];norm+=q;v+=q*c[k];
        }
        assert(fabs(norm-1)<2e-10);
        out[0]=v;
    }
};
extern "C" Spin* create(int n,double*J,double*W){return new Spin(n,J,W);}
extern "C" void drop(Spin* obj){delete obj;}
extern "C" void batch(Spin* obj,int count,int method,double*params,double*out){
    for(int i=0;i<count;++i){
        double*r=params+i*12;
        obj->value(int(r[0]),r+2,r+7,r[1],method,out+3*i);
    }
}
