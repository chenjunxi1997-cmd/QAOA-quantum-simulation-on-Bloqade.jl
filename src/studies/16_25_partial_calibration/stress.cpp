#include "wave.cpp"
extern "C" double joint(int n,double*j,double*w,double*offset,double*out,double gain){
    Wave a(n,j,w,offset,1,gain);
    for(int k=1;k<=8;k++){
        a.prefix(k,0);State v=a.getstate();
        for(int l=0;l<2;l++)for(int q=0;q<2;q++){
            a.use(v);if(l)a.diag(2-k*.25);
            double h=q?-7.85:7.85;
            a.pulse(.105,h);State z=a.getstate();
            for(int u=0;u<2;u++)out[((u*2+l)*2+q)*8+k-1]=a.full(z,h,double(u));
        }
    }
    return a.drift;
}
