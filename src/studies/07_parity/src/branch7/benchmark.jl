include("scan.jl")
verifylock("GRID")
# Full-cost serial comparison: no shared first layer, identical initial state cached.
function evaluate8(g,m,hs,phase,method,ks=1:8)
    values=Float64[]
    for k in ks
        h=hs[k]
        v=copy(m.v)
        phase!(v,m,h.a[1],v)
        mix!(v,m,.15,method)
        push!(values,outcome(v,g,m,h,phase,method))
    end
    values
end
function benchmark()
    gs=graphs()
    open(out*"/timings.csv","w") do io
        println(io,"seed,n,f,p,rep,method,proxy8,verify2,Q")
        for g in gs
            g.seed%100==0 || continue
            m=init(g.J,fill(.5,g.n))
            phase=cis.(-π.*g.occ)
            for p in (3,5)
                hs=[durations(g,p,"fixed",k) for k=1:8]
                for rep=0:3
                    for method in circshift([:exact,:match,:mid],rep)
                        t=@elapsed v=evaluate8(g,m,hs,phase,method)
                        u=0.
                        if method!=:exact
                            ks=sortperm(v,rev=true)[1:2]
                            u=@elapsed v=evaluate8(g,m,hs,phase,:exact,ks)
                        end
                        rep>0 && put(io,g.seed,g.n,g.f,p,rep,method,t,u,maximum(v))
                    end
                end
            end
            flush(io)
        end
    end
    seal("TIMING",["timings"])
end
@time benchmark()
