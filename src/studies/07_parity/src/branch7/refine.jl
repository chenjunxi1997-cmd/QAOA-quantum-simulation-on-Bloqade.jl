# Exploratory grid after all three primary tests. Interpolate the second gap only.
include("scan.jl")
verifylock("GRID")
function finepanel(g,p)
    m=init(g.J,fill(.5,g.n))
    io=IOBuffer()
    h=durations(g,p,"cap",1)
    phases=[cis.((-q*π/16).*g.occ) for q=0:16]
    for k=4:32
        x=k/16
        h.a[1]=x
        function firstmix(method)
            v=copy(m.v)
            phase!(v,m,x,v)
            mix!(v,m,.15,method)
        end
        a,b,c=firstmix(:mid),firstmix(:match),firstmix(:exact)
        for j=0:4
            h.a[2]=.25+j/4*(2-x)
            total=.1+sum(h.a)+sum(h.b)
            @assert abs(total-(1.17+x+j/4*(2-x)))<1e-10
            for q in (j in (0,4) ? (0:16) : (0:16:16))
                phase=phases[q+1]
                put(io,g.seed,g.f,p,j,q,k,total,outcome(a,g,m,h,phase,:mid),
                    outcome(b,g,m,h,phase,:match),outcome(c,g,m,h,phase,:exact))
            end
        end
    end
    String(take!(io))
end
function refine()
    jobs=[Threads.@spawn finepanel(g,p) for g in graphs() if g.n==12 for p in (5,3)]
    open(out*"/refined.csv","w") do io
        println(io,"seed,f,p,j,q,k,T,mid,match,Q")
        for (i,t) in enumerate(jobs)
            print(io,fetch(t))
            flush(io);println(i);flush(stdout)
        end
    end
    @assert length(rows("refined"))==27840
    seal("REFINED",["refined"])
end
@time refine()
