# Exploratory: isolate fixed-mode projection, test cap-mode pulse order at fixed totals.
include("search.jl")
verifylock("SEARCH")
function starts(g,p)
    io=IOBuffer()
    m=init(g.J,fill(.5,g.n))
    for mode in ("fixed","cap"),j=1:3
        h=domain(g,p,"A",mode).project(template(g,p,"A"))
        x=copy(h)
        if mode=="cap"
            x[1:2:end].=mean(h[1:2:end])
            x[2:2:end].=mean(h[2:2:end])
        end
        a=optimize(g,m,p,"U",mode,j;start=x)
        @assert maximum(abs.(first(a).h-x))<1e-10
        for (i,r) in enumerate(a)
            put(io,g.seed,g.n,g.f,p,mode,methods[j],"U",i,r.t,r.q,r.h...,fill("",10-2p)...)
        end
    end
    String(take!(io))
end
function teststart()
    jobs=[Threads.@spawn starts(g,p) for g in graphs() for p in (3,5)]
    open(out*"/start.csv","w") do io
        println(io,"seed,n,f,p,mode,method,arm,eval,T,Q,g1,b1,g2,b2,g3,b3,g4,b4,g5,b5")
        foreach(t->print(io,fetch(t)),jobs)
    end
    seal("START",["start"])
end
@time teststart()
