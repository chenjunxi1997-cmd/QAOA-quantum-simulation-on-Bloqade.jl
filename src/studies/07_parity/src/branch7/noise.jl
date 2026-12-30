include("scan.jl")
verifylock("FORECAST")
function kick!(v,draw,dt)
    prob=-expm1(-dt/20)/2
    mask=sum(Int(draw[j]<prob)<<(j-1) for j in eachindex(draw))
    if mask!=0
        @inbounds for k=0:length(v)-1
            isodd(count_ones(k&mask)) && (v[k+1]=-v[k+1])
        end
    end
    v
end
function realization(g,r;clean=false)
    rng=MersenneTwister(UInt32[g.seed+9000+r,g.seed])
    gain=clean ? 1. : 1+.01randn(rng)
    delta=clean ? 0. : .03randn(rng)
    J=clean ? g.J : coupling(g.x+.08randn(rng,3,g.n))
    draw=clean ? ones(g.n,6) : rand(rng,g.n,6)
    d=diagcost(J)
    # n=(I-Z)/2, nominal Delta_i=2 sum_j J0_ij kept fixed.
    for j=1:g.n
        h=sum(g.J[j,:])-sum(J[j,:])
        @inbounds for k=0:length(d)-1
            d[k+1]+=h*(1-2*((k>>(j-1))&1))
        end
    end
    buf=zeros(ComplexF64,2length(d))
    v=zeros(ComplexF64,length(d));v[1]=1.
    propagate!(v,d,fill(2.5π*gain,g.n),[.1],buf)
    @. v*=im^(g.occ%4)
    kick!(v,view(draw,:,1),.1)
    (;n=g.n,d,buf,v,x=fill(7.85gain,g.n),draw,delta)
end
function noisevalue(g,m,h,q)
    z=copy(m.v)
    for j in eachindex(h.a)
        j==2 && (@. z*=cis(-(q*π/4+m.delta)*g.occ))
        phase!(z,m,h.a[j],z)
        propagate!(z,m.d,m.x,[h.b[j]],m.buf)
        kick!(z,view(m.draw,:,j+1),h.a[j]+h.b[j])
    end
    @assert abs(norm(z)-1)<1e-9
    Q(z,g.C)
end
function samples(g)
    io=IOBuffer()
    for r=1:32
        m=realization(g,r)
        for q in (0,4),p in (3,5),mode in ("cap","fixed"),k=1:8
            h=durations(g,p,mode,k)
            put(io,g.seed,r,q,p,mode,k,noisevalue(g,m,h,q))
        end
    end
    String(take!(io))
end
function runnoise()
    jobs=[Threads.@spawn samples(g) for g in graphs() if g.n==12]
    open(out*"/noise.csv","w") do io
        println(io,"seed,r,q,p,mode,k,Q")
        for (i,t) in enumerate(jobs)
            print(io,fetch(t))
            flush(io);println(i);flush(stdout)
        end
    end
    @assert length(rows("noise"))==24576
    seal("NOISE",["noise"])
end
abspath(PROGRAM_FILE)==(@__FILE__) && (@time runnoise())
