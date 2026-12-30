include("optimize.jl")
locked()
function controls(g,p)
    io=IOBuffer()
    m=init(g.J,fill(.5,g.n))
    x=only(filter(r->r.arm=="X",selected(g,p)))
    for arm in ("Z","Zplus","X0")
        pool=arm=="X0" ? [(;q=score(g,m,x.h,0),h=x.h,code=0)] : search(g,m,p,arm)
        if arm=="Z"
            @assert pool[33].q==maximum(r.q for r in pool[1:32])
        end
        for (i,r) in enumerate(pool)
            put(io,g.seed,g.n,g.f,p,arm,i,r.q,r.code,r.h...,fill("",10-2p)...)
        end
    end
    String(take!(io))
end
jobs=[Threads.@spawn controls(g,p) for g in graphs() for p in (3,5)]
open(out*"/control.csv","w") do io
    println(io,readline(out*"/selected.csv"))
    foreach(t->print(io,fetch(t)),jobs)
end
println(hexfile(out*"/control.csv"))
