include("core.jl")
@assert hexfile(out*"/bank.csv")==bankhash
const bank=rows("bank")
function projectbox(y,lo,hi,t)
    @assert sum(lo)<t<sum(hi)
    l=minimum(lo-y);r=maximum(hi-y)
    for _=1:70
        z=(l+r)/2
        if sum(clamp.(y.+z,lo,hi))>t
            r=z
        else
            l=z
        end
    end
    clamp.(y.+(l+r)/2,lo,hi)
end
function startpulse(g,p,long,lo,hi)
    r=only(filter(r->r[1]==string(p) && r[2]==(long ? "B" : "A"),bank))
    x=parse.(Float64,r[5:4+2p])
    x[1:2:end] ./= g.s
    # Retain the source first long pulse and distribute remaining cost
    # time in proportion to the template before projection.
    x[2:2:end]=clamp.(x[2:2:end],.025,.215)
    j=long ? 3 : 1
    avail=total(g,p)-.1-sum(x[2:2:end])-(long ? x[1] : 0.)
    x[j:2:end].*=max(avail,.001)/sum(x[j:2:end])
    projectbox(x,lo,hi,total(g,p)-.1)
end
function propose(x,lo,hi,order,u,step)
    for i in order,j in order
        i==j && continue
        a=max(lo[i]-x[i],x[j]-hi[j])
        b=min(hi[i]-x[i],x[j]-lo[j])
        radius=min(hi[i]-lo[i],hi[j]-lo[j])*.42*.08^((step-1)/31)
        a=max(a,-radius); b=min(b,radius)
        b-a>1e-8 || continue
        delta=a+u*(b-a)
        y=copy(x);y[i]+=delta;y[j]-=delta
        return y
    end
    error("no feasible transfer")
end
function search(g,m,p,arm)
    long=arm in ("B","P")
    lo,hi=ranges(g,p,long)
    rng=MersenneTwister(g.seed+10000p)
    prng=MersenneTwister(g.seed+10000p+750000)
    initial=startpulse(g,p,long,lo,hi)
    rule=arm=="P" && 2g.odd<g.n ? (1<<p)-1 : 0
    trace=NamedTuple[]
    x=initial;code=rule
    for run=1:2
        top=-Inf
        for step=1:32
            if step==1
                y=run==1 ? initial : projectbox(lo.+rand(rng,2p).*(hi-lo),lo,hi,total(g,p)-.1)
                mask=rule
                if arm in ("X","Z","Zplus") && run==2
                    y=copy(x)
                    if arm=="X"
                        mask=1<<rand(prng,0:p-1)
                    elseif arm=="Zplus"
                        extra=MersenneTwister(g.seed+10000p+770000)
                        y=propose(x,lo,hi,randperm(extra,2p),rand(extra),1)
                    end
                end
            else
                y=propose(x,lo,hi,randperm(rng,2p),rand(rng),step)
                mask=code
                if arm=="X" && run==2 && (step==2 || rand(prng)<.35)
                    mask=step==2 ? 0 : xor(code,1<<rand(prng,0:p-1))
                end
            end
            @assert all(lo.-1e-10 .<= y .<= hi.+1e-10) && abs(sum(y)+.1-total(g,p))<1e-10
            q=score(g,m,y,mask)
            if q>top
                top=q;x=y;code=mask
            end
            push!(trace,(;q,h=y,code=mask))
        end
    end
    trace
end
function optimizeone(g,p)
    io=IOBuffer();sel=IOBuffer()
    m=init(g.J,fill(.5,g.n))
    library=Dict(arm=>search(g,m,p,arm) for arm in ("A","B","X"))
    library["P"]=g.f==1 ? library["B"] : search(g,m,p,"P")
    library["C"]=[library["A"][1:32];library["P"][1:32]]
    @assert library["A"][1:32]==library["X"][1:32]
    for arm in ("A","B","P","X","C")
        trc=library[arm]
        k=argmax([r.q for r in trc])
        for (i,r) in enumerate(trc)
            row=(g.seed,g.n,g.f,p,arm,i,r.q,r.code,r.h...,fill("",10-2p)...)
            put(io,row...)
            i==k && put(sel,row...)
        end
    end
    String(take!(io)),String(take!(sel))
end
function optimizeall()
    jobs=[Threads.@spawn optimizeone(g,p) for g in graphs() for p in (3,5)]
    done=fetch.(jobs)
    for (k,name) in enumerate(("trace","selected"))
        open(out*"/"*name*".csv","w") do io
            println(io,"seed,n,f,p,arm,eval,Q,code,g1,b1,g2,b2,g3,b3,g4,b4,g5,b5")
            foreach(z->print(io,z[k]),done)
        end
    end
    open(out*"/LOCK.sha256","w") do io
        for name in ("bank.csv","graphs.csv","attempts.csv","trace.csv","selected.csv")
            println(io,hexfile(out*"/"*name),"  ",name)
        end
    end
    locked()
end
abspath(PROGRAM_FILE)==(@__FILE__) && (@time optimizeall())
