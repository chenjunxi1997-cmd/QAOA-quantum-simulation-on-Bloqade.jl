using Optim
include("core.jl")
reuse("../branch_geometry/graphs.jl","3f1f00468594d023ed1b4f6cb109e142d9ed60e866b7ac008dcb21d582cc9d97",
      "function good(","function generate(")
function topology(n,f,seed)
    rng=MersenneTwister(seed)
    e=Tuple{Int,Int}[]
    if f==1
        free=[1]
        for j=2:2:n-2
            i=splice!(free,rand(rng,eachindex(free)))
            append!(e,[(i,j),(i,j+1),(j,j+1)])
            append!(free,[j,j+1])
        end
        push!(e,(rand(rng,free),n))
    else
        h=n÷2
        append!(e,[(i,i+h) for i=1:h])
        for offset in (0,h)
            append!(e,[(i+offset,i+offset+1) for i=1:h-1])
        end
        for i in randperm(rng,h-1)[1:2]
            push!(e,rand(rng,Bool) ? (i,i+h+1) : (i+1,i+h))
        end
    end
    @assert length(unique(e))==length(e)
    w=.5 .+ .5rand(MersenneTwister(seed+1000),length(e))
    w .*= .75/mean(w)
    W=zeros(n,n)
    for ((i,j),v) in zip(e,w)
        W[i,j]=W[j,i]=v
    end
    @assert good(W,1)
    W
end
function sample(n,f,quota,base=5710000)
    io=IOBuffer();attempt=IOBuffer()
    start=base+1000n+100f
    for seed=start:start+499
        W=topology(n,f,seed)
        x,it=layout(W,seed)
        J=physical(W,x)
        put(attempt,seed,n,f,it,isnothing(J) ? "separation" : "ok")
        isnothing(J) && continue
        for i=1:n,j=i:n
            put(io,seed,n,f,i,j,W[i,j],J[i,j],x[:,i]...)
        end
        quota-=1
        quota==0 && return (String(take!(io)),String(take!(attempt)))
    end
    error("quota failed $n $f")
end
function design()
    jobs=[Threads.@spawn sample(n,f,num) for (n,num) in ((12,6),(16,4),(18,2)) for f=1:2]
    items=fetch.(jobs)
    for (i,key,h) in [(1,"graphs","seed,n,f,i,j,w,J,x,y,z"),(2,"attempts","seed,n,f,it,status")]
        open(out*"/"*key*".csv","w") do io
            println(io,h)
            foreach(z->print(io,z[i]),items)
        end
    end
    gs=graphs()
    open(out*"/times.csv","w") do io
        println(io,"seed,p,mode,k,T,g1,g2,g3,g4,g5,b1,b2,b3,b4,b5")
        for g in gs,p in (3,5),mode in ("cap","fixed"),k=1:8
            h=durations(g,p,mode,k)
            put(io,g.seed,p,mode,k,h.t,h.a...,fill("",5-p)...,h.b...,fill("",5-p)...)
        end
    end
    seal("INPUT",["graphs","attempts","times"])
end
abspath(PROGRAM_FILE)==(@__FILE__) && (@time design())
