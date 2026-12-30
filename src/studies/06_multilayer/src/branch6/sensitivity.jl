# Exploratory, separate from the four locked tests. Reuse 3.2 A and U.
include("search.jl")
verifylock("SEARCH")
function extra(g,p)
    io=IOBuffer()
    m=init(g.J,fill(.5,g.n))
    for lim in (3.2,2.4,2.8),mode in (lim==3.2 ? ("cap","fixed") : ("cap",)),
        j=1:3,arm in (lim==3.2 ? ("B",) : ("A","B","U"))
        x=template(g,p,"A")
        arm=="B" && (x[1]=1.65/g.s)
        history=optimize(merge(g,(limit=lim,)),m,p,arm,mode,j;start=x)
        for (i,r) in enumerate(history)
            put(io,g.seed,g.n,g.f,p,mode,methods[j],arm,lim,i,r.t,r.q,r.h...,fill("",10-2p)...)
        end
    end
    String(take!(io))
end
function sweep()
    jobs=[Threads.@spawn extra(g,p) for g in graphs() for p in (3,5)]
    open(out*"/sensitivity.csv","w") do io
        println(io,"seed,n,f,p,mode,method,arm,limit,eval,T,Q,g1,b1,g2,b2,g3,b3,g4,b4,g5,b5")
        for (i,t) in enumerate(jobs)
            print(io,fetch(t))
            flush(io);println(i);flush(stdout)
        end
    end
    seal("EXTRA",["sensitivity"])
end
@time sweep()
