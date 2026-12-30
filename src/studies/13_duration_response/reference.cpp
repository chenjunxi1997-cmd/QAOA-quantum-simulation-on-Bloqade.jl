#include "base.cpp"
extern "C" void grid(int n,double*J,double*W,int N,double*u,double*out){
 Spin m(n,J,W);
 for(int k=1;k<=8;k++){
    double x=.25*k;
    for(int clock=0;clock<2;clock++)for(int q=0;q<2;q++){
        // Each exact reference starts from an unapproximated common prefix.
        m.re=m.rr;m.im=m.ii;m.diag(x);m.cheb(.15,7.85);
        m.diag(.25+clock*(2-x));double h=q?-7.85:7.85;
        V pre=m.re,pim=m.im;
        for(int i=0;i<N;i++){
            m.re=pre;m.im=pim;
            if(u[i]==0.){m.cheb(.21,h);m.diag(.25);m.cheb(.21,h);}
            else{
                for(int l=0;l<=3;l++){
                    m.cheb(.105,h);
                    if(l<3)m.diag(l==1?.25-u[i]/6:u[i]/12);
                }
            }
            double norm=0.,v=0.;
            for(int j=0;j<m.L;j++){double p=m.re[j]*m.re[j]+m.im[j]*m.im[j];norm+=p;v+=p*m.c[j];}
            assert(fabs(norm-1)<2e-10);
            out[i]=v;
        }
        // Direct moment-matched comparator on the 9 test points. 0 is merged.
        for(int i=0;i<9;i++){
            double g[]={x,.25+clock*(2-x),u[i]/12,.25-u[i]/6,u[i]/12};
            double b[]={.15,.105,.105,.105,.105};
            if(i==0){b[1]=b[2]=.21;g[2]=.25;}
            double res[3]={};
            m.value(i==0?3:5,g,b,q*pi,2,res);
            out[N+i]=res[0];
        }
        out+=N+9;
    }
 }
}
