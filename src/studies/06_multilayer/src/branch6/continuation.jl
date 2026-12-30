# Exploratory after observing the one-step results. Same exact input state.
include("predict.jl")
verifylock("GRID")
function finish(g)
    h=template(g,5,"A")
    m=init(g.J,fill(.5,g.n))
    io=IOBuffer()
    for l=1:5,k=1:40
        x=copy(h)
        x[2l-1]=.05k/g.s
        # Exact prefix, then use a uniform propagator type through layer 5.
        v=forward(m,x[1:2l-2])
        function result(method)
            z=copy(v)
            for j=l:5
                a,b=x[2j-1:2j]
                if method==:exact
                    step!(z,m,x,0,j)
                else
                    phase!(z,m,a,z)
                    theta=15.7b
                    r=method==:mid ? b/4 : acos(sin(theta)/theta)/31.4
                    rx!(z,g.n,b/2-r)
                    phase!(z,m,b/2,z)
                    rx!(z,g.n,2r)
                    phase!(z,m,b/2,z)
                    rx!(z,g.n,b/2-r)
                end
            end
            @assert abs(norm(z)-1)<1e-9
            Q(z,g.C)
        end
        put(io,g.seed,l,k,.1+sum(x),result(:mid),result(:match),result(:exact))
    end
    String(take!(io))
end
function tabulate()
    jobs=[Threads.@spawn finish(g) for g in graphs()]
    open(out*"/continuation.csv","w") do io
        println(io,"seed,layer,k,T,mid,match,Q")
        foreach(t->print(io,fetch(t)),jobs)
    end
    seal("SUFFIX",["continuation"])
end
@time tabulate()
