include("optimize.jl")
locked()
function matchone(g,p)
    io=IOBuffer()
    m=init(g.J,fill(.5,g.n))
    for arm in ("A","B","P")
        seed=g.seed+10000p
        rng=MersenneTwister(seed)
        long=arm!="A"
        mask=arm=="P" && g.f==2 ? (1<<p)-1 : 0
        lo,hi=ranges(g,p,long)
        x=startpulse(g,p,long,lo,hi)
        for run=1:2
            top=-Inf
            for step=1:32
                if step==1
                    y=run==1 ? copy(x) : lo.+rand(rng,2p).*(hi-lo)
                    for (j,S) in ((1,2/g.s),(2,.15p))
                        idx=j:2:2p
                        y[idx]=projectbox(y[idx],lo[idx],hi[idx],S)
                    end
                else
                    idx=(iseven(step) ? 1 : 2):2:2p
                    y=propose(x,lo,hi,idx[randperm(rng,p)],rand(rng),step)
                end
                @assert abs(sum(y[1:2:end])-2/g.s)<1e-10 && abs(sum(y[2:2:end])-.15p)<1e-10
                @assert all(lo.-1e-10 .<= y .<= hi.+1e-10)
                q=score(g,m,y,mask)
                if q>top
                    x=y;top=q
                end
                put(io,g.seed,g.n,g.f,p,arm,32*(run-1)+step,q,mask,y...,fill("",10-2p)...)
            end
        end
    end
    String(take!(io))
end
jobs=[Threads.@spawn matchone(g,p) for g in graphs() for p in (3,5)]
open(out*"/exposure.csv","w") do io
    println(io,readline(out*"/trace.csv"))
    foreach(t->print(io,fetch(t)),jobs)
end
