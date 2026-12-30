include("noise.jl")
open(out*"/delay.csv","w") do io
    println(io,"seed,f,p,arm,minwindow,delay,Q,lost")
    for g in graphs(),p in (3,5)
        ctx=context(g)
        z=draw(g,p,MersenneTwister(g.seed+100000p+2000000))
        for w in protocols(g,p)
            window=minimum(w.h[2l-1] for l=1:p if l==1 || sgn(w.code,l)!=sgn(w.code,l-1))
            for d in (0.,.04,.08,.16,.24)
                q,_,lost=actual(ctx,g,w,z,:none,d)
                @assert (window>=d-1e-10)==(lost<1e-10)
                put(io,g.seed,g.f,p,w.arm,window,d,q,lost)
            end
        end
    end
end
