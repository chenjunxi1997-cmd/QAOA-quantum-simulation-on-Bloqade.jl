#include <cmath>
#include <cstring>
#include <vector>
using B=double __attribute__((vector_size(64)));
inline B get(const std::vector<double>& x,int i){B a;memcpy(&a,x.data()+i,64);return a;}
inline void put(std::vector<double>& x,int i,B a){memcpy(x.data()+i,&a,64);}
inline B cube(B x){
    return __builtin_shufflevector(x,x,1,0,3,2,5,4,7,6)+__builtin_shufflevector(x,x,2,3,0,1,6,7,4,5)+__builtin_shufflevector(x,x,4,5,6,7,0,1,2,3);
}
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
    Spin(int n,const double*J,const double*W,const double*offset=nullptr):n(n),L(1<<n),d(L),c(L),occ(L),re(L),im(L),pr(L),pii(L),ar(L),ai(L),rr(L),ii(L){
        assert(n>=3); R=0;
        if(offset)for(int i=0;i<n;++i){
            R+=fabs(offset[i])*.5;
            for(int k=0;k<L;++k)d[k]+=offset[i]*(.5-((k>>i)&1));
        }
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
            for(int k=0;k<L;k+=8){
                B a=get(ar,k),z=get(ai,k),u=cube(a),v=cube(z);
                for(int j=8;j<L;j*=2){
                    u+=get(ar,k^j);v+=get(ai,k^j);
                }
                B D=get(d,k),x=get(pr,k)+f*(D*z+field*v),y=get(pii,k)-f*(D*a+field*u);
                put(pr,k,x);put(pii,k,y);
                put(re,k,get(re,k)+b*x);put(im,k,get(im,k)+b*y);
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

extern "C" Spin* noisy(int n,double*J,double*W,double*offset){return new Spin(n,J,W,offset);}
extern "C" void law(Spin* obj, double*r,double*out,double*prob,double*cost){
    obj->value(int(r[0]),r+2,r+7,r[1],0,out);
    for(int k=0;k<obj->L;++k){
        prob[k]=obj->re[k]*obj->re[k]+obj->im[k]*obj->im[k];
        cost[k]=obj->c[k];
    }
}
