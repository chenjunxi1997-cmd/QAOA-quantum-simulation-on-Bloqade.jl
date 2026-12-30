include("core.jl")
locked()
const nlib=abspath(out,"nojump.so")
@assert hexfile(out*"/control.csv")=="4c46e07f2cae67ab77df253d6d1959609a8b4a45648bb58d8c8cfdcb338088b7"
const ctrls=rows("control")
function protocols(g,p)
    v=selected(g,p)
    for a in ("Z","Zplus","X0")
        pool=filter(r->parse(Int,r[1])==g.seed && parse(Int,r[4])==p && r[5]==a,ctrls)
        r=argmax(r->parse(Float64,r[7]),pool)
        push!(v,(;arm=a,q=parse(Float64,r[7]),code=0,h=parse.(Float64,r[9:8+2p])))
    end
    v
end
function onsite!(d,h)
    for i in eachindex(h)
        @inbounds @simd for k=0:length(d)-1
            d[k+1]+=h[i]*(1-2*((k>>(i-1))&1))
        end
    end
    d
end
function readout(g)
    a=.91;b=.07
    wd=vec(sum(g.W,dims=2))
    onsite!(a^2 .*g.C .+ (1-b^2-a^2)/2,(-a*b/sum(wd)).*wd)
end
function draw(g,p,rng)
    x=g.x+.05randn(rng,3,g.n)
    J=[i==j ? 0. : K6/norm(x[:,i]-x[:,j])^6 for i=1:g.n,j=1:g.n]
    dpos=onsite!(diagcost(J),vec(sum(g.J-J,dims=2)))
    amp=(1+.008randn(rng)) .+ .018randn(rng,g.n)
    det=(.18randn(rng) .+ .50randn(rng,g.n))./2
    field=onsite!(zeros(length(g.C)),det)
    # A homogeneous candidate process upper bounds both jump intensities.
    events=Tuple{Float64,Int,Float64}[]
    t=0.
    while true
        t+=randexp(rng)/(.03g.n)
        t>=total(g,p) && break
        push!(events,(t,rand(rng,1:g.n),3rand(rng)))
    end
    (;amp,dpos,field,events)
end
function kick!(v,i,u)
    h=1<<(i-1)
    if u<2
        @inbounds @simd for j=0:length(v)-1
            j&h!=0 && (v[j+1]=-v[j+1])
        end
    else
        prob=0.
        @inbounds @simd for j=0:length(v)-1
            prob+=j&h!=0 ? abs2(v[j+1]) : 0.
        end
        u-2>=prob && return
        @inbounds for k=1:2h:length(v),j=k:k+h-1
            v[j]=v[j+h]/sqrt(prob)
            v[j+h]=0.
        end
    end
end
function move!(v,d,x,t,ctx,open_sys)
    t<=1e-14 && return
    if isnothing(x)
        if open_sys
            @. v*=exp(t*(ctx.loss-im*d))
        else
            @. v*=cis(-t*d)
        end
    elseif open_sys
        R=maximum(abs,d)+sum(abs,x)+maximum(abs,ctx.loss)
        count=ccall((:nojump,nlib),Cint,(Cint,Ptr{ComplexF64},Ptr{Float64},Ptr{Float64},
          Ptr{Float64},Cdouble,Cdouble,Ptr{ComplexF64}),length(x),v,d,ctx.loss,x,R,t,ctx.buf)
        @assert count>0
    else
        propagate!(v,d,x,[t],ctx.buf)
    end
    if open_sys
        z=norm(v)
        @assert 0<z<=1+1e-9
        v ./= z
    end
end
function context(g)
    d=diagcost(g.J)
    (;d,buf=zeros(ComplexF64,2length(d)),loss=[-.005count_ones(k) for k=0:length(d)-1],
      unit=ones(g.n),obs=readout(g),rot=[im^(count_ones(k)%4) for k=0:length(d)-1])
end
function actual(ctx,g,w,z,mode,delay)
    joint=mode==:joint
    open_sys=joint || mode==:deco
    amp=(joint || mode==:amp) ? z.amp : ctx.unit
    d=joint ? z.dpos+z.field : mode==:pos ? z.dpos : mode==:det ? ctx.d+z.field : ctx.d
    events=z.events
    v=zeros(ComplexF64,length(d));v[1]=1.
    clock=0.;idx=1
    function segment(t,x)
        stop=clock+t
        while open_sys && idx<=length(events) && events[idx][1]<stop
            at,i,u=events[idx]
            move!(v,d,x,at-clock,ctx,true)
            kick!(v,i,u)
            clock=at;idx+=1
        end
        move!(v,d,x,stop-clock,ctx,open_sys)
        clock=stop
    end
    # In the preparation frame S† |0><1| S differs by a global jump phase only.
    segment(.1,(2.5π).*amp)
    v .*=ctx.rot
    lost=0.
    for l=1:length(w.h)÷2
        a,b=w.h[2l-1:2l]
        switch=l==1 || sgn(w.code,l)!=sgn(w.code,l-1)
        off=switch ? clamp(delay-a,0.,b) : 0.
        lost+=off
        segment(a+off,nothing)
        segment(b-off,(sgn(w.code,l)*7.85).*amp)
    end
    @assert abs(clock-.1-sum(w.h))<1e-10 && abs(norm(v)-1)<1e-8
    Q(v,g.C),Q(v,ctx.obs),lost
end
function simulate(g,p)
    ctx=context(g)
    rng=MersenneTwister(g.seed+100000p+2000000)
    draws=[draw(g,p,rng) for _=1:96]
    io=IOBuffer()
    cache=Dict{Tuple,Vector{Tuple}}()
    for w in protocols(g,p)
        key=(w.code,w.h...)
        vals=get!(cache,key) do
            q,rd,_=actual(ctx,g,w,draws[1],:none,0.)
            q40=actual(ctx,g,w,draws[1],:none,.04)[1]
            q80,_,lost=actual(ctx,g,w,draws[1],:none,.08)
            @assert abs(q-w.q)<1e-9 && abs(q40-q)<1e-9
            res=Tuple[]
            for (i,z) in enumerate(draws)
                raw,full,_=actual(ctx,g,w,z,:joint,.08)
                extra=i<=24 ? [actual(ctx,g,w,z,k,0.)[1] for k in (:pos,:amp,:det,:deco)] : fill("",4)
                push!(res,(i,q,rd,q40,q80,lost,raw,full,extra...))
            end
            res
        end
        for line in vals
            put(io,g.seed,g.n,g.f,p,w.arm,line...)
        end
    end
    String(take!(io))
end
function evaluate()
    jobs=[Threads.@spawn simulate(g,p) for g in graphs() for p in (3,5)]
    open(out*"/noise.csv","w") do io
        println(io,"seed,n,f,p,arm,trial,nominal,readout,t40,t80,lost,raw,joint,pos,amp,det,deco")
        for (i,t) in enumerate(jobs)
            print(io,fetch(t))
            if i%4==0
                flush(io);println("tasks ",i);flush(stdout)
            end
        end
    end
end
abspath(PROGRAM_FILE)==(@__FILE__) && (@time evaluate())
