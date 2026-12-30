include("optimize.jl")
locked()
function cross(g,p,t,k)
    io=IOBuffer()
    m=init(g.J,fill(.5,g.n))
    test=merge(g,(;clock=t,seed=g.seed+10000000k))
    base=selected(g,p)
    for arm in ("A","B","P","X","Zplus")
        trace=search(test,m,p,arm)
        r=argmax(x->x.q,trace)
        if p==t && k==0 && arm!="Zplus"
            old=only(filter(x->x.arm==arm,base))
            @assert r.code==old.code && norm(r.h-old.h)<1e-12 && abs(r.q-old.q)<1e-10
        end
        put(io,g.seed,g.n,g.f,p,t,k,arm,total(test,p),r.q,r.code,r.h...,fill("",10-2p)...)
    end
    String(take!(io))
end
function runall()
    jobs=[Threads.@spawn cross(g,p,t,k) for k=0:2 for g in graphs() for p in (3,5) for t in (3,5)]
    open(out*"/cross.csv","w") do io
        println(io,"seed,n,f,p,t,k,arm,T,Q,code,g1,b1,g2,b2,g3,b3,g4,b4,g5,b5")
        for (i,t) in enumerate(jobs)
            print(io,fetch(t))
            if i%24==0
                flush(io);println("completed ",i);flush(stdout)
            end
        end
    end
end
@time runall()
