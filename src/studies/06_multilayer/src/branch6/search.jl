include("core.jl")
verifylock("INPUT")
const budget=64
const methods=("FD","NM","GP")
function domain(g,p,arm,mode)
    lo,hi=ranges(g,p,arm=="B")
    arm=="U" && (hi[1:2:end].=3.1)
    scale=repeat([.25/g.s,.035],p)
    available=get(g,:limit,3.2)-.1
    @assert sum(lo)<available<sum(hi)
    function project(y)
        h=clamp.(y,lo,hi)
        mode=="cap" && sum(h)<=available && return h
        l=minimum(lo-y);r=maximum(hi-y)
        for _=1:56
            z=(l+r)/2
            if sum(clamp.(y.+z,lo,hi))>available
                r=z
            else
                l=z
            end
        end
        clamp.(y.+(l+r)/2,lo,hi)
    end
    (;lo,hi,scale,project)
end
# All routines ask for exactly one full objective per call to evaluate,
# including derivative probes, retractions and rejected proposals.
function finite!(evaluate,history,start,d,rng)
    x=start
    evaluate(x)
    alpha=1.
    while length(history)<budget
        grad=zeros(length(x))
        base=last(history).q
        for j in eachindex(x)
            h=zeros(length(x));h[j]=.002*d.scale[j]
            a=evaluate(x+h).q
            length(history)==budget && return
            b=evaluate(x-h).q
            length(history)==budget && return
            grad[j]=(a-b)/.004
        end
        direction=d.scale.*grad./max(norm(grad),1e-14)
        accepted=false
        for _=1:5
            z=evaluate(x+alpha*direction)
            if z.q>base
                x=z.h
                alpha=min(1.,alpha*1.35)
                accepted=true
                break
            end
            length(history)==budget && return
            alpha*=.45
        end
        if !accepted && length(history)<budget
            x=argmax(r->r.q,history).h
            alpha=.25
            z=evaluate(x+alpha*d.scale.*randn(rng,length(x)))
            x=z.h
        end
    end
end
function simplex!(evaluate,history,start,d,rng)
    simplex=[evaluate(start)]
    for j in eachindex(start)
        x=copy(start)
        x[j]+=(d.hi[j]-x[j]>.6d.scale[j] ? 1. : -1.)*.65d.scale[j]
        push!(simplex,evaluate(x))
    end
    while length(history)<budget
        sort!(simplex,by=r->-r.q)
        c=mean(r.h for r in simplex[1:end-1])
        w=simplex[end]
        y=evaluate(2c-w.h)
        length(history)==budget && break
        if y.q>simplex[1].q
            z=evaluate(c+2*(y.h-c))
            simplex[end]=z.q>y.q ? z : y
        elseif y.q>simplex[end-1].q
            simplex[end]=y
        else
            target=y.q>w.q ? y : w
            z=evaluate((c+target.h)/2)
            if z.q>target.q
                simplex[end]=z
            else
                for j=2:length(simplex)
                    length(history)==budget && return
                    simplex[j]=evaluate((simplex[1].h+simplex[j].h)/2)
                end
            end
        end
    end
end
function matern(x,y,scale)
    a=0.
    @inbounds for i in eachindex(x)
        a+=abs2((x[i]-y[i])/scale[i])
    end
    z=sqrt(5a/length(x))
    (1+z+z^2/3)*exp(-z)
end
function bo!(evaluate,history,start,d,rng)
    evaluate(start)
    L=zeros(budget,budget)
    v=zeros(budget)
    y=zeros(budget)
    for n=1:budget-1
        x=history[n].h
        for i=1:n
            a=matern(x,history[i].h,d.scale)+(i==n ? 1e-6 : 0.)
            for j=1:i-1
                a-=L[n,j]*L[i,j]
            end
            L[n,i]=i==n ? sqrt(a) : a/L[i,i]
        end
        best=argmax(z->z.q,history).h
        if n<6
            evaluate(start+(.2n).*d.scale.*randn(rng,length(start)))
            continue
        end
        loc=mean(z.q for z in history)
        sd=max(.005,std(z.q for z in history))
        for i=1:n
            a=(history[i].q-loc)/sd
            for j=1:i-1
                a-=L[i,j]*y[j]
            end
            y[i]=a/L[i,i]
        end
        acq=-Inf
        proposal=best
        for k=1:96
            z=randn(rng,length(start))
            h=d.project((k<=80 ? best : start)+(.06,.22,.65,1.35)[mod1(k,4)].*d.scale.*z)
            mu=0.;var=1.
            for i=1:n
                a=matern(h,history[i].h,d.scale)
                @inbounds for j=1:i-1
                    a-=L[i,j]*v[j]
                end
                v[i]=a/L[i,i]
                mu+=y[i]*v[i];var-=v[i]^2
            end
            score=mu+1.5sqrt(max(0.,var))
            if score>acq
                acq=score;proposal=h
            end
        end
        evaluate(proposal)
    end
end
function optimize(g,m,p,arm,mode,j;start=template(g,p,arm))
    d=domain(g,p,arm,mode)
    history=NamedTuple[]
    function evaluate(y)
        @assert length(history)<budget
        h=d.project(y)
        t=.1+sum(h)
        @assert all(d.lo.-1e-10 .<= h .<= d.hi.+1e-10)
        @assert mode=="cap" ? t<=get(g,:limit,3.2)+1e-10 : abs(t-3.2)<1e-10
        q=Q(forward(m,h),g.C)
        item=(;q,t,h)
        push!(history,item)
        item
    end
    rng=MersenneTwister(g.seed+10000p+100000j)
    (finite!,simplex!,bo!)[j](evaluate,history,d.project(start),d,rng)
    @assert length(history)==budget
    history
end
function panel(g,p)
    m=init(g.J,fill(.5,g.n))
    io=IOBuffer()
    for mode in ("cap","fixed"),j=1:3,arm in ("A","B","U")
        for (i,r) in enumerate(optimize(g,m,p,arm,mode,j))
            put(io,g.seed,g.n,g.f,p,mode,methods[j],arm,i,r.t,r.q,r.h...,fill("",10-2p)...)
        end
    end
    String(take!(io))
end
function runall()
    jobs=[Threads.@spawn panel(g,p) for g in graphs() for p in (3,5)]
    open(out*"/trace.csv","w") do io
        println(io,"seed,n,f,p,mode,method,arm,eval,T,Q,g1,b1,g2,b2,g3,b3,g4,b4,g5,b5")
        for (i,t) in enumerate(jobs)
            print(io,fetch(t))
            flush(io);println(i);flush(stdout)
        end
    end
    seal("SEARCH",["trace"])
end
abspath(PROGRAM_FILE)==(@__FILE__) && (@time runall())
