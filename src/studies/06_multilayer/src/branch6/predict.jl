include("core.jl")
verifylock("INPUT")
function rx!(v,n,t)
    c=cos(7.85t);s=-im*sin(7.85t)
    for j=1:n
        b=1<<(j-1)
        @inbounds for k=1:2b:length(v)
            @simd for i=k:k+b-1
                a,z=v[i],v[i+b]
                v[i]=c*a+s*z
                v[i+b]=s*a+c*z
            end
        end
    end
    v
end
function estimate(v,m,g,b,offset)
    y=copy(v)
    rx!(y,g.n,b/2-offset)
    phase!(y,m,b/2,y)
    rx!(y,g.n,2offset)
    phase!(y,m,b/2,y)
    rx!(y,g.n,b/2-offset)
    @assert abs(norm(y)-1)<1e-10
    Q(y,g.C)
end
function scan(g,exact)
    m=init(g.J,fill(.5,g.n))
    h=template(g,5,"A")
    v=copy(m.v)
    io=IOBuffer()
    for l=1:5
        a,b=h[2l-1:2l]
        θ=15.7b
        offset=acos(sin(θ)/θ)/31.4
        @assert abs(cos(31.4offset)-sin(θ)/θ)<1e-12
        for k=1:40
            y=copy(v)
            phase!(y,m,.05k/g.s,y)
            if exact
                propagate!(y,m.d,m.x,[b],m.buf)
                @assert abs(norm(y)-1)<1e-9
                put(io,g.seed,g.n,g.f,l,k,Q(y,g.C))
            else
                put(io,g.seed,g.n,g.f,l,k,round(Int,20a*g.s),b,offset,
                    estimate(y,m,g,b,0.),estimate(y,m,g,b,b/4),estimate(y,m,g,b,offset))
            end
        end
        step!(v,m,h,0,l)
    end
    String(take!(io))
end
function runscan(exact)
    exact && verifylock("FORECAST")
    name=exact ? "grid" : "forecast"
    jobs=[Threads.@spawn scan(g,exact) for g in graphs()]
    open(out*"/"*name*".csv","w") do io
        println(io,"seed,n,f,layer,k,"*(exact ? "Q" : "base,beta,offset,single,mid,match"))
        foreach(t->print(io,fetch(t)),jobs)
    end
    seal(uppercase(name),[name])
end
abspath(PROGRAM_FILE)==(@__FILE__) && (@time runscan(ARGS==["exact"]))
