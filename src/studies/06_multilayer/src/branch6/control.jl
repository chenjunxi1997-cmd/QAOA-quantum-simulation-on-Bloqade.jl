# Exploratory continuation controls. Identical prefix, scanned layer, time and D.
include("core.jl")
verifylock("SUFFIX")
function control(g)
    m=init(g.J,fill(.5,g.n))
    h=template(g,5,"A")
    io=IOBuffer()
    for l=1:5
        v=forward(m,h[1:2l-2])
        uniform=copy(h)
        if l<5
            for i=2l+1:2l+2
                uniform[i:2:end].=mean(h[i:2:end])
            end
        end
        @assert abs(sum(h)-sum(uniform))<1e-10
        for k=1:40
            y=copy(v)
            phase!(y,m,.05k/g.s,y)
            propagate!(y,m.d,m.x,[h[2l]],m.buf)
            function scoreend(x,code)
                w=copy(y)
                for j=l+1:5
                    step!(w,m,x,code,j)
                end
                @assert abs(norm(w)-1)<1e-9
                Q(w,g.C)
            end
            put(io,g.seed,l,k,Q(y,g.C),scoreend(uniform,0),scoreend(h,31))
        end
    end
    String(take!(io))
end
function allcontrols()
    jobs=[Threads.@spawn control(g) for g in graphs()]
    open(out*"/control.csv","w") do io
        println(io,"seed,layer,k,off,uniform,minus")
        foreach(t->print(io,fetch(t)),jobs)
    end
    seal("CONTROL",["control"])
end
@time allcontrols()
