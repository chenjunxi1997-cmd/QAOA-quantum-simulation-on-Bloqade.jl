isdefined(Main,:K6) || include("core.jl")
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
function mix!(v,m,b,method)
    if method==:exact
        propagate!(v,m.d,m.x,[b],m.buf)
    else
        theta=15.7b
        r=method==:mid ? b/4 : acos(sin(theta)/theta)/31.4
        @assert 0<r<b/2
        method==:match && @assert abs(cos(31.4r)-sin(theta)/theta)<1e-12
        rx!(v,m.n,b/2-r)
        phase!(v,m,b/2,v)
        rx!(v,m.n,2r)
        phase!(v,m,b/2,v)
        rx!(v,m.n,b/2-r)
    end
    v
end
# Conjugate the whole suffix by exp(i phi N). Its final diagonal cancels from Q.
function outcome(v,g,m,h,phase,method)
    z=v.*phase
    for j=2:length(h.b)
        phase!(z,m,h.a[j],z)
        mix!(z,m,h.b[j],method)
    end
    @assert abs(norm(z)-1)<1e-9
    Q(z,g.C)
end
sigmas(g)=g.n==12 ? (0.,.08,.16) : (0.,)
angles(g)=g.n==12 ? (0,1,2,3,4) : (0,4)
function panel(g,sigma,exact)
    J=coupling(g.x+sigma*randn(MersenneTwister(g.seed+8000),3,g.n))
    m=init(J,fill(.5,g.n))
    io=IOBuffer()
    for q in angles(g)
        phase=cis.((-q*π/4).*g.occ)
        for k=1:8
            function firstmix(method)
                v=copy(m.v)
                phase!(v,m,k/4,v)
                mix!(v,m,.15,method)
            end
            vs=exact ? (firstmix(:exact),) : (firstmix(:mid),firstmix(:match))
            for p in (3,5),mode in ("cap","fixed")
                h=durations(g,p,mode,k)
                if exact
                    put(io,g.seed,g.n,g.f,sigma,q,k,p,mode,outcome(vs[1],g,m,h,phase,:exact))
                else
                    put(io,g.seed,g.n,g.f,sigma,q,k,p,mode,outcome(vs[1],g,m,h,phase,:mid),
                        outcome(vs[2],g,m,h,phase,:match))
                end
            end
        end
    end
    String(take!(io))
end
function runscan(exact)
    exact && verifylock("FORECAST")
    name=exact ? "grid" : "forecast"
    gs=reverse(graphs())
    jobs=[Threads.@spawn panel(g,sigma,exact) for g in gs for sigma in sigmas(g)]
    open(out*"/"*name*".csv","w") do io
        println(io,"seed,n,f,sigma,q,k,p,mode,"*(exact ? "Q" : "mid,match"))
        for (i,t) in enumerate(jobs)
            print(io,fetch(t))
            flush(io);println(i);flush(stdout)
        end
    end
    @assert length(rows(name))==6528
    seal(uppercase(name),[name])
end
abspath(PROGRAM_FILE)==(@__FILE__) && (@time runscan(ARGS==["exact"]))
