include("design.jl")
include("scan.jl")
function fresh()
    data=[sample(16,f,6,6810000) for f=1:2]
    for (i,key,h) in [(1,"holdout","seed,n,f,i,j,w,J,x,y,z"),(2,"trials","seed,n,f,it,status")]
        open(out*"/"*key*".csv","w") do io
            println(io,h)
            foreach(z->print(io,z[i]),data)
        end
    end
    seal("FRESH",["holdout","trials"])
end
function independentpanel(g,exact)
    m=init(g.J,fill(.5,g.n))
    io=IOBuffer()
    for q in (0,3,4)
        phase=cis.((-q*π/4).*g.occ)
        for k=2:16
            function firstmix(method)
                v=copy(m.v)
                phase!(v,m,k/8,v)
                mix!(v,m,.15,method)
            end
            vs=exact ? (firstmix(:exact),) : (firstmix(:mid),firstmix(:match))
            for p in (3,5),mode in ("cap","fixed")
                h=durations(g,p,mode,k/2)
                if exact
                    put(io,g.seed,g.f,p,mode,q,k,h.t,outcome(vs[1],g,m,h,phase,:exact))
                else
                    put(io,g.seed,g.f,p,mode,q,k,h.t,outcome(vs[1],g,m,h,phase,:mid),
                        outcome(vs[2],g,m,h,phase,:match))
                end
            end
        end
    end
    String(take!(io))
end
function follow(exact)
    exact || fresh()
    verifylock("FRESH")
    exact && verifylock("NOMINATE")
    name=exact ? "evaluate" : "nominate"
    gs=graphs("holdout",12)
    jobs=[Threads.@spawn independentpanel(g,exact) for g in gs]
    open(out*"/"*name*".csv","w") do io
        println(io,"seed,f,p,mode,q,k,T,"*(exact ? "Q" : "mid,match"))
        for t in jobs
            print(io,fetch(t))
            flush(io)
        end
    end
    @assert length(rows(name))==2160
    seal(uppercase(name),[name])
end
@time follow(ARGS==["exact"])
