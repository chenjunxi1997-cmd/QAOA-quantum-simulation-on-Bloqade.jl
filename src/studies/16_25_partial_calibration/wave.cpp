#include "base.cpp"
#include <array>
#include <cstdio>
using std::vector;
struct State { V x,y; };
struct Wave:Spin {
    int shape;double gain;
    V oldx[4],oldy[4];
    double drift=0.,diam;
    Wave(int n,double*j,double*w,double*offset,int shape,double gain):
        Spin(n,j,w,offset),shape(shape),gain(gain) {
        diam=*std::max_element(d.begin(),d.end())-*std::min_element(d.begin(),d.end());
        for(int i=0;i<4;i++){oldx[i].resize(L);oldy[i].resize(L);}
        std::fill(re.begin(),re.end(),0.);std::fill(im.begin(),im.end(),0.);re[0]=1.;
        pulse(.1,2.5*pi);
        for(int k=0;k<L;k++){
            int j=int(occ[k])%4;
            if(j&1){std::swap(re[k],im[k]);re[k]*=-1;}
            if(j>=2){re[k]*=-1;im[k]*=-1;}
        }
        check();rr=re;ii=im;
    }
    void check(){
        double a=0;
        for(int i=0;i<L;i++)a+=re[i]*re[i]+im[i]*im[i];
        drift=std::max(drift,std::abs(a-1));
        assert(std::abs(a-1)<2.e-10);
    }
    inline B sumx(const V&z,int k) const {
        B v=cube(get(z,k));for(int j=8;j<L;j*=2)v+=get(z,k^j);return v;
    }
    // Local power series on y in [0,1], c_0 initial state.
    // (l+1)c_{l+1}=-i*T*(D*c_l+sum_d f_d X c_{l-d}).
    template<int D> void edge(double T,const double *f) {
        ar=re;ai=im;
        for(int m=0;m<130;m++){
            double t=T/(m+1),peak=0.;
            for(int k=0;k<L;k+=8){
                B u=sumx(ar,k),v=sumx(ai,k);
                put(oldx[m%4],k,u);put(oldy[m%4],k,v);
                B ax=f[0]*u,ay=f[0]*v;
                for(int l=1;l<=D;l++)if(m>=l){
                    ax+=f[l]*get(oldx[(m-l)&3],k);ay+=f[l]*get(oldy[(m-l)&3],k);
                }
                B dd=get(d,k),x=t*(dd*get(ai,k)+ay),y=-t*(dd*get(ar,k)+ax);
                put(pr,k,x);put(pii,k,y);
                put(re,k,get(re,k)+x);put(im,k,get(im,k)+y);
                if(m>=19&&m%4==3){
                    B e=x*x+y*y;
                    for(int j=0;j<8;j++)peak=std::max(peak,e[j]);
                }
            }
            ar.swap(pr);ai.swap(pii);
            if(m>=19 && m%4==3 && peak<1.e-43)return;
        }
        assert(false);
    }
    void ramp(double h,int fall){
        if(shape==1){double b[]={fall?h:0.,fall?-h:h};edge<1>(.05,b);}
        else for(int i=0;i<2;++i){
            double x=i*.5,r=.5;
            double b[]={x*x*(3-2*x),6*x*(1-x)*r,3*(1-2*x)*r*r,-2*r*r*r};
            if(fall){b[0]-=1.;h=-h;}
            for(double &t:b)t*=h;
            edge<3>(.025,b);
            if(fall)h=-h;
        }
    }
    void pulse(double t,double h){
        h*=gain;
        if(!shape){cheb(t,h);return;}
        ramp(h,0);cheb(t-.05,h);ramp(h,1);
    }
    State getstate() const { return {re,im}; }
    void use(const State&s){re=s.x;im=s.y;}
    State prefix(int k,int a){
        re=rr;im=ii;diag(k*.25);pulse(.15,7.85);diag(.25+a*(2-k*.25));check();
        return getstate();
    }
    double score(){
        check();double z=0.;
        for(int i=0;i<L;i++)z+=c[i]*(re[i]*re[i]+im[i]*im[i]);
        return z;
    }
    double full(const State&after1,double h,double u){
        use(after1);
        for(int j=0;j<3;j++){diag(j==1?.25-u/6:u/12);pulse(.105,h);}
        return score();
    }
    double merged(const State&pre,double h,int pad){
        use(pre);if(pad && shape)diag(.05);
        pulse(.21,h);diag(.25);pulse(.21,h);
        if(pad && shape)diag(.05);
        return score();
    }
};
constexpr int MAXD=8;
struct Result {
    double cf[9]={},theta=0.,high[8]={},norm=0.,diam=0.;
    int m=0;
    void eval(double u,double &p,double &e)const{
        double z=u-.5,r=fabs(z);p=cf[m];
        for(int k=m-1;k>=0;k--)p=p*z+cf[k];
        double U=std::pow(r,m+1)*theta;
        e=U*(1+.5*U);
        for(int k=m+1;k<=2*m;k++)e+=std::abs(high[k-m-1])*std::pow(r,k);
        double S=.5;
        for(int k=1;k<=m+1;k++)S*=r*diam/(3*k);
        e=std::min(S,e)+1.e-10;
    }
};
struct Jet{
    vector<State> v[4];  // v0 contains the common first driven state, v3 output
    double h; int depth=-1;
    Jet(const State&after1,double h):h(h){v[0].push_back(after1);}
    // Advance only the requested extra powers. The center phase is independent of order.
    void advance(Wave &A,int to){
        for(int k=depth+1;k<=to;k++){
            for(int j=0;j<3;j++){
                double slope=(j==1?-2.:1.)/12.;
                std::fill(A.re.begin(),A.re.end(),0.);std::fill(A.im.begin(),A.im.end(),0.);
                for(int l=(j==0?k:0);l<=k;l++){
                    auto &s=v[j][k-l];double fac=1.;
                    for(int e=1;e<=l;e++)fac*=slope/e;
                    const V &x=(l&1)?s.y:s.x,&y=(l&1)?s.x:s.y;
                    double f=(l&2)?-fac:fac,sy=(l&1)?-1:1;
                    for(int i=0;i<A.L;i++){
                        double a=f;for(int e=0;e<l;e++)a*=A.d[i];
                        A.re[i]+=a*x[i];A.im[i]+=sy*a*y[i];
                    }
                }
                A.diag(j==1?1./6:1./24);
                A.pulse(.105,h);
                v[j+1].push_back(A.getstate());
            }
        }
        depth=to;
    }
    Result bounds(const Wave&A)const{
        int m=depth;Result R;R.m=m;R.diam=A.diam;
        for(int j=0;j<3;j++)for(int k=0;k<=m && k<int(v[j].size());k++){
            int l=m+1-k;double a=1.;
            for(int e=1;e<=l;e++)a*=(j==1?2.:1.)/(12*e);
            auto &s=v[j][k];double sum=0.;
            for(int i=0;i<A.L;i++){
                double w=a;for(int b=0;b<l;b++)w*=A.d[i];
                sum+=w*w*(s.x[i]*s.x[i]+s.y[i]*s.y[i]);
            }
            R.theta+=sqrt(sum);
        }
        double norm[9]={};
        for(int a=0;a<=m;a++)for(int b=0;b<=a;b++){
            const State &s=v[3][a],&t=v[3][b];double c=0,n=0;
            for(int i=0;i<A.L;i++){
                double p=s.x[i]*t.x[i]+s.y[i]*t.y[i];
                n+=p;c+=(A.c[i]-.5)*p;
            }
            int l=a+b;double f=a==b?1.:2.;
            if(l<=m){R.cf[l]+=f*c;norm[l]+=f*n;}
            else R.high[l-m-1]+=f*c;
        }
        R.cf[0]+=.5;
        for(int l=0;l<=m;l++)R.norm=std::max(R.norm,fabs(norm[l]-(l==0)));
        assert(R.norm<2.e-10);return R;
    }
};
extern "C" Wave* loadwave(int n,double*J,double*W,double*offset,int m,double gain){
    return new Wave(n,J,W,offset,m,gain);
}
extern "C" void closewave(Wave* A){delete A;}
extern "C" void predict(Wave*A,int k,int a,int q,double*out){
    double h=q?-7.85:7.85;
    A->prefix(k,a);A->pulse(.105,h);
    Jet J(A->getstate(),h);J.advance(*A,8);Result r=J.bounds(*A);
    for(double x:r.cf)*out++=x;
    *out++=r.theta;*out++=r.diam;*out++=r.norm;
    for(double x:r.high)*out++=x;
}
extern "C" void reference(Wave*A,int k,int a,int q,int tiny,double*out){
    double h=q?-7.85:7.85;State v=A->prefix(k,a);A->pulse(.105,h);State z=A->getstate();
    *out++=A->full(z,h,0.);*out++=A->full(z,h,1.);
    if(!tiny){*out++=A->merged(v,h,0);*out++=A->merged(v,h,1);}
    *out++=A->drift;
}
