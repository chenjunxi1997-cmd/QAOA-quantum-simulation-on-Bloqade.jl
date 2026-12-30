// Phase 15. Differentiated Taylor propagator and a separate Phase 14 score solver.
#include "wave.cpp"
struct Block {
    int op; // 0 diagonal, 1 driven, 2 frame conversion
    double t,h,h1;
    vector<State> c;
};
struct Adjoint: Wave {
    State state,lambda,aux;
    vector<Block> tape;
    V g; // derivative with respect to the diagonal Hamiltonian in the bit basis
    Adjoint(int n,double*j,double*w,double*offset):Wave(n,j,w,offset,1,1.),state{V(L),V(L)},lambda{V(L),V(L)},aux{V(L),V(L)},g(L){}
    inline void frame(State&v,bool inverse){
        for(int i=0;i<L;i++){
            int p=int(occ[i])%4;
            if(inverse)p=(4-p)%4;
            double x=v.x[i],y=v.y[i];
            if(p&1){v.x[i]=-y;v.y[i]=x;}
            if(p>=2){v.x[i]*=-1;v.y[i]*=-1;}
        }
    }
    void diagonal(double t){
        if(!t)return;
        for(int i=0;i<L;i++){
            double co=cos(t*d[i]),si=sin(t*d[i]),x=state.x[i],y=state.y[i];
            state.x[i]=co*x+si*y;state.y[i]=co*y-si*x;
        }
        tape.push_back({0,t,0,0,{state}});
    }
    void block(double t,double h,double h1){
        tape.push_back({1,t,h,h1,{}});
        auto& p=tape.back().c;
        p.reserve(72);p.push_back(state);
        V xx(L),yy(L);
        for(int m=0;m<90;m++){
            p.push_back({V(L),V(L)});
            State &nxt=p.back(),&cur=p[m];
            double fac=t/(m+1),peak=0.;
            for(int i=0;i<L;i+=8){
                B a=sumx(cur.x,i),b=sumx(cur.y,i),dd=get(d,i);
                B dx=fac*(dd*get(cur.y,i)+h*b+h1*get(yy,i));
                B dy=-fac*(dd*get(cur.x,i)+h*a+h1*get(xx,i));
                put(xx,i,a);put(yy,i,b);
                put(nxt.x,i,dx);put(nxt.y,i,dy);
                put(state.x,i,get(state.x,i)+dx);put(state.y,i,get(state.y,i)+dy);
                if(m%4==3 && m>=19){
                    B f=dx*dx+dy*dy;
                    for(int j=0;j<8;j++)peak=std::max(peak,f[j]);
                }
            }
            if(m%4==3 && m>=19 && peak<1e-42)return;
        }
        assert(false);
    }
    void drive(double t,double h){
        block(.05,0,h);
        int pieces=(t>.14?3:2);
        for(int j=0;j<pieces;j++)block((t-.05)/pieces,h,0);
        block(.05,h,-h);
    }
    void backward(Block& step){
        if(step.op==2){frame(lambda,true);return;}
        if(step.op==0){
            auto& v=step.c[0];
            for(int i=0;i<L;i++){
                double co=cos(step.t*d[i]),si=sin(step.t*d[i]),x=lambda.x[i],y=lambda.y[i];
                g[i]+=2*step.t*(x*v.y[i]-y*v.x[i]);
                lambda.x[i]=co*x-si*y;lambda.y[i]=co*y+si*x;
            }
            return;
        }
        auto& p=step.c;
        // lambda stores the adjoint of the sum of coefficients.
        // next is the total adjoint of c_(m+1), xx/yy contain X on the next higher adjoint.
        State next=lambda;
        V xx(L),yy(L);
        for(int m=int(p.size())-2;m>=0;--m){
            double f=step.t/(m+1),f2=step.t*step.h1/(m+2);
            for(int i=0;i<L;i+=8){
                B x=get(next.x,i),y=get(next.y,i),a=sumx(next.x,i),b=sumx(next.y,i);
                B dd=get(d,i);
                B u=get(lambda.x,i)-f*(dd*y+step.h*b)-f2*get(yy,i);
                B v=get(lambda.y,i)+f*(dd*x+step.h*a)+f2*get(xx,i);
                put(g,i,get(g,i)+2*f*(x*get(p[m].y,i)-y*get(p[m].x,i)));
                put(xx,i,a);put(yy,i,b);
                put(aux.x,i,u);put(aux.y,i,v);
            }
            next.x.swap(aux.x);next.y.swap(aux.y);
        }
        lambda.x.swap(next.x);lambda.y.swap(next.y);
    }
    void row(int k,int a,int q,int u,double*out){
        tape.clear();std::fill(g.begin(),g.end(),0.);
        state={V(L),V(L)};state.x[0]=1.;
        drive(.10,2.5*pi);frame(state,false);
        tape.push_back({2,0.,0.,0.,{}});
        diagonal(.25*k);drive(.15,7.85);diagonal(.25+a*(2-.25*k));
        double h=q?-7.85:7.85;
        drive(.105,h);
        for(int j=0;j<3;j++){diagonal(j==1?.25-u/6.:u/12.);drive(.105,h);}
        double y=0.,ss=0.;
        for(int i=0;i<L;i++){
            double p=state.x[i]*state.x[i]+state.y[i]*state.y[i];
            ss+=p;y+=p*c[i];
        }
        assert(fabs(ss-1)<1e-10);
        *out++=y;
        for(int i=0;i<L;i++){
            lambda.x[i]=(c[i]-y)*state.x[i];lambda.y[i]=(c[i]-y)*state.y[i];
        }
        for(auto it=tape.rbegin();it!=tape.rend();++it)backward(*it);
        // Frozen detunings: dD/dJ_ij=4 n_i n_j up to identity. Global phase has zero derivative.
        double zero=0.;for(double x:g)zero+=x;
        *out++=zero;
        for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
            int mask=(1<<i)+(1<<j);
            double grad=0.;
            for(int b=0;b<L;b++)if((b&mask)==mask)grad+=g[b];
            *out++=4*grad;
        }
    }
};
extern "C" void sensitivity(int n,double*j,double*w,double*offset,double*out){
    Adjoint a(n,j,w,offset);
    for(int u=0;u<2;u++)for(int l=0;l<2;l++)for(int q=0;q<2;q++)for(int k=1;k<=8;k++){
        a.row(k,l,q,u,out);out+=2+n*(n-1)/2;
    }
}
// Undifferentiated reference. Reuses all common prefixes and the first tail drive.
extern "C" double gold(int n,double*j,double*w,double*offset,double*out){
    Wave a(n,j,w,offset,1,1.);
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
