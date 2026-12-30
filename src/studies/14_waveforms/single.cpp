#include "wave.cpp"
#include <ctime>
using Group=std::array<State,8>;
constexpr int G=17;
struct Bench{
    Wave& A;
    Group p[2];
    Bench(Wave &a):A(a){
        for(int k=1;k<=8;k++)for(int l=0;l<=1;l++)p[l][k-1]=A.prefix(k,l);
    }
    void run(int a,int q,int mode,double*out){
        // mode 0 adaptive, 1 fixed M8, 2/3 Chebyshev 4/7 nodes, 4 direct
        double h=q?-7.85:7.85;
        Group start;
        for(int i=0;i<8;i++){
            A.use(p[a][i]);A.pulse(.105,h);start[i]=A.getstate();
        }
        double val[G][8]={},err[G][8]={};
        int m=0,cost=8;
        int fb[G]={};
        if(mode<2){
            vector<Jet> js;js.reserve(8);
            for(auto &x:start)js.emplace_back(x,h);
            for(m=(mode==0?2:8);m<=8;m+=2){
                for(int i=0;i<8;i++){
                    cost+=3*(m-js[i].depth);
                    js[i].advance(A,m);
                    Result r=js[i].bounds(A);
                    for(int t=0;t<G;t++)r.eval(t/16.,val[t][i],err[t][i]);
                }
                bool done=true;
                for(int t=0;t<G;t++){
                    double lo[]={-1e200,-1e200},hi[]={-1e200,-1e200};
                    bool ok=true;
                    for(int i=0;i<8;i++){
                        lo[i/4]=std::max(lo[i/4],val[t][i]-err[t][i]);
                        hi[i/4]=std::max(hi[i/4],val[t][i]+err[t][i]);
                        ok &= err[t][i]<=.0001;
                    }
                    ok &= lo[0]>=hi[1]||lo[1]>hi[0];
                    fb[t]=(!ok);done &= ok;
                }
                if(done||m==8)break;
            }
            if(mode==0)for(int t=0;t<G;t++)if(fb[t])for(int i=0;i<8;i++){
                val[t][i]=A.full(start[i],h,t/16.);err[t][i]=0;cost+=3;
            }
        }else if(mode==4){
            for(int t=0;t<G;t++)for(int i=0;i<8;i++){
                val[t][i]=A.full(start[i],h,t/16.);cost+=3;
            }
        }else{
            int n=(mode==2?4:(mode>4?mode:7));double nd[7],wt[7],scores[7][8];
            for(int j=0;j<n;j++){
                double angle=(j+.5)*pi/n;nd[j]=(1+cos(angle))/2;wt[j]=(j%2?-1:1)*sin(angle);
                for(int i=0;i<8;i++){scores[j][i]=A.full(start[i],h,nd[j]);cost+=3;}
            }
            for(int t=0;t<G;t++){
                double u=t/16.,den=0.;
                for(int j=0;j<n;j++){
                    if(fabs(u-nd[j])<1e-14){
                        den=1.;std::copy(scores[j],scores[j]+8,val[t]);break;
                    }
                    double c=wt[j]/(u-nd[j]);den+=c;
                    for(int i=0;i<8;i++)val[t][i]+=c*scores[j][i];
                }
                for(double&x:val[t])x/=den;
            }
        }
        for(int t=0;t<G;t++){
            *out++=m;*out++=cost;*out++=fb[t];
            for(double x:val[t])*out++=x;
            for(double x:err[t])*out++=x;
        }
    }
};
extern "C" Bench* precompute(Wave* a){return new Bench(*a);}
extern "C" void dropbench(Bench*b){delete b;}
extern "C" void trial(Bench*b,int mode,double*out){
    for(int a=0;a<2;a++)for(int q=0;q<2;q++){
        b->run(a,q,mode,out);
        out+=G*19;
    }
}
