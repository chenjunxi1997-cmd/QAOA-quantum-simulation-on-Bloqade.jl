include("make.jl")
extract(orig,"function make_reg3_graph(")
const dir=out*"/pairs"
mkpath(dir)
function makepair(n,seed,slot)
    E=make_reg3_graph(n,seed)
    x,y=first(E)
    k=findfirst(e->!(x in e || y in e),E)
    s=(.85,1.05,1.25,1.45)[mod1(slot,4)]
    w=rand(MersenneTwister(seed+1000),length(E))
    w=slot<=4 ? .65 .+ .2w : .5 .+ .5w
    records=NamedTuple[]
    for condition in ("parent","removed")
        W=zeros(n,n)
        for (l,(i,j)) in enumerate(E)
            condition=="removed" && (l==1 || l==k) && continue
            W[i,j]=W[j,i]=w[l]
        end
        W .*= .75s/mean(W[W.>0])
        good(W,1) || return nothing,"topology"
        r,it=layout(W,seed)
        J=physical(W,r)
        J===nothing && return nothing,"separation"
        push!(records,(;seed,n,slot,condition,W,J,r,it,s=mean(W[W.>0])/.75))
    end
    records,"ok"
end
function build(n)
    accepted=NamedTuple[]
    logs=String[]
    start=1520000+1000n
    for seed=start:start+399
        slot=length(accepted)÷2+1
        g,status=makepair(n,seed,slot)
        push!(logs,join((seed,n,slot,status),","))
        isnothing(g) && continue
        append!(accepted,g)
        length(accepted)==16 && break
    end
    accepted,logs
end
function design()
    jobs=[Threads.@spawn build(n) for n in (12,16,18)]
    parts=fetch.(jobs)
    gs=vcat(first.(parts)...)
    open(dir*"/attempts.csv","w") do io
        line(io,"seed,n,slot,status")
        foreach(r->println(io,r),vcat(last.(parts)...))
    end
    open(dir*"/graphs.csv","w") do io
        line(io,"seed,n,slot,condition,scale,i,j,w,J,x,y,z")
        for g in gs,i=1:g.n,j=i:g.n
            line(io,g.seed,g.n,g.slot,g.condition,g.s,i,j,g.W[i,j],g.J[i,j],g.r[:,i]...)
        end
    end
    coefs=[parse.(Float64,split(x,',')[2:4]) for x in readlines(out*"/coefficients.csv")[2:end]]
    open(dir*"/frozen.csv","w") do io
        line(io,"seed,n,slot,condition,scale,shift,comm,control,physical")
        for g in gs
            W,J=g.W,g.J
            denom=sum(W)/2
            hi=fill(-Inf,2,2)
            for k=0:26,l=6:9
                a=k/10/g.s+.05
                t=l*π/10
                b=t/15.7
                j=1+(k>10)
                hi[j,1]=max(hi[j,1],formula(W,J,denom,a+b/2,t))
                hi[j,2]=max(hi[j,2],formula(W,J,denom,a,t)+b*response(W,J,denom,a,t))
            end
            delta=hi[1,:]-hi[2,:]
            pred=[dot(coefs[i],[1.,delta[i],g.s]) for i=1:2]
            line(io,g.seed,g.n,g.slot,g.condition,g.s,delta...,pred...)
        end
    end
    println("independent parents ",length(gs)÷2," frozen ",bytes2hex(sha256(read(dir*"/frozen.csv"))))
    flush(stdout)
end
abspath(PROGRAM_FILE)==(@__FILE__) && design()
