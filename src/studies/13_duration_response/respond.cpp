#include "base.cpp"
using std::vector;
constexpr int P=8;
using Series=vector<V>;
double poly(const Series& a,int p,int l,double x){
    double y=a[p][l];
    for(int i=p-1;i>=0;i--)y=a[i][l]+x*y;
    return y;
}
// Each row stores Q0..Q8, spectral width, norm diagnostic,
// then 18 entries for each order: defects(3), uniform state coefficient,
// norm, normalized expectation, centered residual norm, 8 high terms, three padding.
extern "C" void responses(int n,double*J,double*W,double* out){
 Spin m(n,J,W);
 const double width=*std::max_element(m.d.begin(),m.d.end())-*std::min_element(m.d.begin(),m.d.end());
 for(int k=1;k<=8;k++){
    double x=.25*k;
    m.re=m.rr;m.im=m.ii;m.diag(x);m.cheb(.15,7.85);
    V a=m.re,b=m.im;
    for(int clock=0;clock<2;clock++)for(int q=0;q<2;q++){
        m.re=a;m.im=b;m.diag(.25+clock*(2-x));double h=q?-7.85:7.85;
        V pre=m.re,pim=m.im;
        for(int center=0;center<2;center++){
            const double u0=.5*center,du=1.-u0;
            Series r(P+1,V(m.L)),z(P+1,V(m.L));
            r[0]=pre;z[0]=pim;
            std::fill(out,out+47,0.);
            out[P+1]=width;
            for(int j=0;j<4;j++){
                double slope=(j==1?-2.:1.)/12.;
                for(int i=0;i<=(j==0?0:P);i++){
                    m.re=r[i];m.im=z[i];
                    m.cheb(.105,h);
                    if(j!=3)m.diag((j==1?.25:0.)+slope*u0);
                    r[i]=m.re;z[i]=m.im;
                }
                if(j==3)break;
                // The exact center phase is already included. Apply the remaining
                // phase exactly on each incoming polynomial (no driven propagation).
                V yr[2]={V(m.L),V(m.L)},yi[2]={V(m.L),V(m.L)};
                double moments[2][P+2]={};
                for(int l=0;l<m.L;l++){
                    double freq=m.d[l]*slope,co=cos(freq*du),si=sin(freq*du);
                    for(int t=0;t<2;t++){
                        int p=4+4*t;
                        double ax=poly(r,p,l,du),ay=poly(z,p,l,du);
                        yr[t][l]=co*ax+si*ay;yi[t][l]=co*ay-si*ax;
                        double v=1.;
                        for(int i=1;i<=p+1;i++){
                            v*=freq/i;
                            int w=p+1-i;
                            moments[t][i]+=v*v*(r[w][l]*r[w][l]+z[w][l]*z[w][l]);
                        }
                    }
                }
                // Descending Taylor convolution for the residual diagonal phase.
                for(int i=P;i>=1;i--){
                    for(int l=0;l<m.L;l++){
                        double ar=1,ai=0,w=m.d[l]*slope;
                        for(int t=1;t<=i;t++){
                            double old=ar;ar=ai*w/t;ai=-old*w/t;
                            r[i][l]+=ar*r[i-t][l]-ai*z[i-t][l];
                            z[i][l]+=ar*z[i-t][l]+ai*r[i-t][l];
                        }
                    }
                }
                for(int t=0;t<2;t++){
                    int p=4+t*4;double ss=0,*o=out+11+18*t;
                    for(int l=0;l<m.L;l++){
                        double dx=yr[t][l]-poly(r,p,l,du),dy=yi[t][l]-poly(z,p,l,du);
                        ss+=dx*dx+dy*dy;
                    }
                    o[j]=sqrt(ss);
                    for(int i=1;i<=p+1;i++)o[3]+=sqrt(moments[t][i]);
                }
            }
            double gram[P+1][P+1]={},norm[2*P+1]={};
            for(int i=0;i<=P;i++)for(int j=0;j<=i;j++){
                double v=0,nn=0;
                for(int l=0;l<m.L;l++){
                    double w=r[j][l]*r[i][l]+z[j][l]*z[i][l];
                    v+=(m.c[l]-.5)*w;nn+=w;
                }
                gram[i][j]=(i==j?1.:2.)*v;
                norm[i+j]+=(i==j?1.:2.)*nn;
                if(i+j<=P)out[i+j]+=gram[i][j];
            }
            out[0]+=.5;
            for(int i=0;i<=P;i++)out[10]=std::max(out[10],std::abs(norm[i]-(i==0)));
            assert(out[10]<1.e-10);
            for(int t=0;t<2;t++){
                int p=4+t*4;double ss=0,val=0,*o=out+11+18*t;
                V prob(m.L);
                for(int l=0;l<m.L;l++){
                    double dx=poly(r,p,l,du),dy=poly(z,p,l,du);
                    prob[l]=dx*dx+dy*dy;
                    ss+=prob[l];val+=m.c[l]*prob[l];
                }
                o[4]=sqrt(ss);o[5]=val/ss;
                double vv=0;
                for(int l=0;l<m.L;l++)vv+=prob[l]*(m.c[l]-o[5])*(m.c[l]-o[5]);
                o[6]=sqrt(vv);
                for(int i=0;i<=p;i++)for(int j=0;j<=i;j++)if(i+j>p)o[7+i+j-p-1]+=gram[i][j];
            }
            out+=47;
        }
    }
 }
}
