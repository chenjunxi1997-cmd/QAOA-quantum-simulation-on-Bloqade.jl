#include "base.cpp"
// Remove scalars. The residual diagonal is D+sum_i (Delta_i-2 sum_j J_ij) Z_i/2.
// dl is the spatial component relative to the global offset.
struct Control:Spin{
    V dl; int mode;
    Control(int n,double*J,double*W,double*offset,double*det,int m):Spin(n,J,W,offset),dl(L),mode(m){
        double top=*std::max_element(det,det+n);
        for(int i=0;i<n;++i)for(int k=0;k<L;++k) dl[k]+=(det[i]-top)*(.5-((k>>i)&1));
        if(mode){
            std::fill(re.begin(),re.end(),0.);std::fill(im.begin(),im.end(),0.);re[0]=1.;
            pulse(.10,2.5*pi,true,false);
            for(int k=0;k<L;++k){
                int j=int(occ[k])%4;
                if(j&1){std::swap(re[k],im[k]);re[k]*=-1;}
                if(j>=2){re[k]*=-1;im[k]*=-1;}
            }
            rr=re;ii=im;
        }
    }
    inline B sumx(const V&z,int k){
        B v=cube(get(z,k));for(int j=8;j<L;j*=2)v+=get(z,k^j);return v;
    }
    // Linear H(v)=H0+v H1, v in [0,1]. Track X sums for both orders in recurrence.
    V ur,ui,vr,vi,wr,wi;
    void ramp(double t,double a,double b,double l0,double l1){
        if(t<1e-13)return;
        if(!ur.size()){for(auto z:{&ur,&ui,&vr,&vi,&wr,&wi})z->resize(L);}
        ar=re;ai=im;
        std::fill(pr.begin(),pr.end(),0.);std::fill(pii.begin(),pii.end(),0.);
        std::fill(ur.begin(),ur.end(),0.);std::fill(ui.begin(),ui.end(),0.);
        for(int m=1;m<=90;m++){
            double f=t/m,peak=0.;
            for(int k=0;k<L;k+=8){
                B z=get(dl,k),D=get(d,k)+l0*z,E=(l1-l0)*z;
                B u=sumx(ar,k),v=sumx(ai,k);
                B x=f*(D*get(ai,k)+a*v+E*get(pii,k)+(b-a)*get(ui,k));
                B y=-f*(D*get(ar,k)+a*u+E*get(pr,k)+(b-a)*get(ur,k));
                put(ur,k,u);put(ui,k,v);
                put(vr,k,x);put(vi,k,y);
                put(re,k,get(re,k)+x);put(im,k,get(im,k)+y);
                if(m%4==0 && m>=20){B e=x*x+y*y;for(int j=0;j<8;++j)peak=std::max(peak,e[j]);}
            }
            ar.swap(pr);ai.swap(pii);ar.swap(vr);ai.swap(vi);
            if(m%4==0 && m>=20 && peak<1e-40)return;
        }
        assert(false);
    }
    void pulse(double t,double h,bool first,bool last){
        if(!mode){cheb(t,h);return;}
        t+=mode==2?.05:0.;
        double up=t<.15-1e-11?floor(t*500+1.e-7)*.001:.05;
        double down=t<.15-1e-11?t-up:.05;
        assert(up>=.05-1.e-10&&down>=.05-1.e-10);
        ramp(up,0,h,first?-1:0,0);
        if(t-up-down>1.e-12)cheb(t-up-down,h);
        if(last){
            double h1=h*.05/down;
            ramp(down-.05,h,h1,0,0);ramp(.05,h1,0,0,-1);
        }else ramp(down,h,0,0,0);
    }
    void evaluate(double*r,double*out){
        int p=int(r[0]);double sg=r[1];
        re=rr;im=ii;
        for(int j=0;j<p;j++){
            if(r[2+j]!=0.)diag(r[2+j]);
            pulse(r[7+j],7.85*(j?sg:1),false,j==p-1);
        }
        double norm=0.,v=0.;
        for(int k=0;k<L;k++){
            double q=re[k]*re[k]+im[k]*im[k];norm+=q;v+=q*c[k];
        }
        out[0]=v;out[1]=norm;
        assert(fabs(norm-1)<2.e-10);
    }
};
extern "C" Control* newcontrol(int n,double*J,double*W,double*off,double*det,int m){return new Control(n,J,W,off,det,m);}
extern "C" void releasec(Control*p){delete p;}
extern "C" void runseq(Control*p,int m,double*r,double*out){for(int i=0;i<m;i++)p->evaluate(r+12*i,out+2*i);}
